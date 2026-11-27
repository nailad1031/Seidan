"""GLM image encoder adapter. Native GPI1 uses linear positions, never Qwen SVE/MRoPE."""
from __future__ import annotations
import array, collections, hashlib, json, os, struct, subprocess, sys, tempfile, threading
from pathlib import Path

class VisionError(RuntimeError):
    def __init__(self,message,status=503):super().__init__(message);self.http_status=status

def _over_context(n,cap):
    # W91: worded like the server's context 400 (server.py prepare) so a client sees one kind of limit, the context
    return ValueError(f"prompt with its images (at least {n} tokens) exceeds the context ({cap}); requests are never truncated")

def _temp_base(value,log=None):
    """W140 layer 4: the checked vision.temp_dir (a Path) or None (key absent / null: the default temp dir).
    Refuses: not a string, relative, a network path (UNC or a mapped network drive), a drive that does not exist,
    a path whose characters the ANSI code page cannot carry (glm-vision.exe gets the paths in its argv), a file,
    a directory that cannot be made.  Leftover strata-glm-vision-* dirs of earlier starts: counted and logged
    (sizes from the directory listing; nothing is opened, nothing is deleted)."""
    if value is None:return None
    if not isinstance(value,str) or not value.strip():raise ValueError("vision temp_dir must be a path string")
    p=Path(value)
    if value.startswith(("\\\\","//")):raise ValueError(f"vision temp_dir {value}: a network path is not accepted")
    if not p.is_absolute():raise ValueError(f"vision temp_dir {value}: an absolute path is needed")
    if os.name=="nt":
        import ctypes
        kind=ctypes.windll.kernel32.GetDriveTypeW(p.anchor)
        if kind==4:raise ValueError(f"vision temp_dir {value}: a network drive is not accepted")
        if kind in (0,1):raise ValueError(f"vision temp_dir {value}: the drive {p.drive} does not exist")
        try:str(p).encode("mbcs",errors="strict")
        except (UnicodeEncodeError,LookupError):raise ValueError(f"vision temp_dir {value}: characters the system code page cannot pass to seidan-vision.exe") from None
    if p.exists() and not p.is_dir():raise ValueError(f"vision temp_dir {value} is a file, not a directory")
    try:p.mkdir(parents=True,exist_ok=True)
    except OSError as error:raise ValueError(f"vision temp_dir {value} cannot be made ({error.strerror or error})") from None
    old=[d for pat in ("seidan-vision-*","sparsion-vision-*","strata-glm-vision-*") for d in p.glob(pat) if d.is_dir()]
    if old:
        size=0
        for d in old:
            for root,_dirs,files in os.walk(d):
                for f in files:
                    try:size+=os.stat(os.path.join(root,f)).st_size
                    except OSError:pass
        line=f"vision temp_dir {p}: {len(old)} leftover vision temp dir(s) of earlier starts, {size/2**20:.1f} MiB (kept)"
        print(line,flush=True)
        if log:
            try:log.write(line+"\n");log.flush()
            except (OSError,ValueError):pass
    return p

class GlmVision:
    def __init__(self,cfg,load,normalize,log=None,env=None):
        self.cfg=dict(cfg);self.load=load;self.normalize=normalize;self.log=log;self.env=env
        if os.name=="nt":
            import ctypes
            ctypes.windll.kernel32.SetErrorMode(0x0001|0x0002|0x8000) # children inherit no crash/error dialogs
        if cfg.get("gpu"):
            raise ValueError("resident GLM vision currently uses the CPU encoder; GPU encoder reservation is pending")
        # W140 layer 4: vision.temp_dir = where the private dir (image work dirs, request-*.gpi) is made; absent or
        # null = the default temp dir as before.  Checked here, at the start (a bad path never waits for an image).
        base=_temp_base(cfg.get("temp_dir"),log)
        try:self.temp=tempfile.TemporaryDirectory(prefix="seidan-vision-",**({} if base is None else {"dir":str(base)}))
        except OSError as error:raise ValueError(f"vision temp_dir {base} is not writable ({error.strerror or error})") from None
        self.dir=Path(self.temp.name);self.cache=collections.OrderedDict();self.lock=threading.Lock()
        self.max_tokens=int(cfg.get("max_tokens",1024));self.threads=int(cfg.get("threads",8))
        if not 16<=self.max_tokens<=8000 or not 1<=self.threads<=32:raise ValueError("vision token/thread limit")
        # W91: the limit of an image prompt is the context, not a byte count.  max_positions = the most ids a prompt
        # with images may have (default 262144 = the 256K context; the server's prompt + max tokens check stays the
        # exact limit).  An image token is one id and one 16 KiB row, so the .gpi is at most ~4 GiB + 2 MiB.
        self.max_positions=int(cfg.get("max_positions",262144))
        if not 1024<=self.max_positions<=1048576:raise ValueError("vision max_positions limit")
        # cache limit in bytes of embeddings (not a count): >= the largest prompt's rows (max_positions x 16 KiB, +256
        # MiB), so a conversation's images stay cached and only new ones are encoded (a 16-entry LRU re-encoded every
        # image past 16, W88; a 1024 MiB cache would re-encode every image past 64 once the 512 MiB cap is gone, W91)
        self.cache_mib=int(cfg.get("cache_mib",max(1024,(self.max_positions*4096*4>>20)+256)));self.cache_bytes=0
        if not 1<=self.cache_mib<=65536:raise ValueError("vision cache_mib limit")
        # W130 (patch B): a stream request whose new images take stream_header_after_s gets its SSE headers and then a
        # keep-alive every stream_keepalive_s (server.py _EarlyHeaders; null = off).  hooks.progress is that request's
        # callback, called before each new image; it may raise to stop encoding for a client that left.
        a=cfg.get("stream_header_after_s",10);self.stream_header_after_s=None if a is None else float(a)
        self.stream_keepalive_s=float(cfg.get("stream_keepalive_s",10));self.hooks=threading.local()
        self.stop_encode_on_disconnect=cfg.get("stop_encode_on_disconnect",True) is not False
        if not (a is None or 0<=self.stream_header_after_s<=240) or not 1<=self.stream_keepalive_s<=60:
            raise ValueError("vision stream keep-alive limit")
        self.allow_remote_urls=bool(cfg.get("allow_remote_urls",False))
        self.allow_local_paths=bool(cfg.get("allow_local_paths",False))
        self.allowed_dirs=tuple(cfg.get("allowed_dirs") or ())
        for key in ("exe","mmproj","model"):
            if not Path(cfg[key]).is_file():raise ValueError(f"vision {key} file missing")

    def _encode(self,fn,*args):
        try:return fn(*args)
        except subprocess.TimeoutExpired as error:raise VisionError("GLM image encoder timed out",504) from error
        except (OSError,KeyError,TypeError,json.JSONDecodeError) as error:
            raise VisionError("GLM image encoder launch/output failed; see the engine log") from error

    def _trim(self,pinned=()):
        """Drop least recently used entries until the cache fits cache_mib; entries of the running request stay."""
        while self.cache_bytes>self.cache_mib*1024*1024:
            old=next((k for k in self.cache if k not in pinned),None)
            if old is None:return
            self.cache_bytes-=len(self.cache.pop(old)[1])

    def _key_checked(self,source):
        limit=64*1024*1024
        if not isinstance(source,str) or not source:
            raise ValueError("invalid or disallowed image source")
        if source.startswith("data:"):
            if len(source)>((limit+2)//3)*4+1024:raise ValueError("image data exceeds64MiB")
            data=self.load(source)
        elif source.startswith(("http://","https://")):
            if not self.allow_remote_urls:
                raise ValueError("remote image URLs are disabled by default; send a data: URL or set vision.allow_remote_urls=true")
            data=self.load(source,allow_remote_urls=True,allow_local_paths=False,allowed_dirs=(),limit=limit)
        else:
            if not self.allow_local_paths:
                raise ValueError("local image paths are disabled by default; send a data: URL or set vision.allow_local_paths=true with vision.allowed_dirs")
            data=self.load(source,allow_remote_urls=False,allow_local_paths=True,allowed_dirs=self.allowed_dirs,limit=limit)
        if len(data)>limit:raise ValueError("image data exceeds64MiB")
        data=self.normalize(data)
        if len(data)>limit:raise ValueError("normalized image exceeds64MiB")
        return hashlib.sha256(data).hexdigest(),data

    def _encode_checked(self,key,data,pinned):
        work=(self.dir/key).resolve()
        if not work.is_relative_to(self.dir.resolve()):raise ValueError("invalid private vision work path")
        work.mkdir()
        try:
            image=work/"input.img";image.write_bytes(data);out=work/"output"
            args=[str(self.cfg["exe"]),"--mmproj",str(self.cfg["mmproj"]),"--model",str(self.cfg["model"]),
                  "--image",str(image),"--out",str(out),"--threads",str(self.threads),"--max-image-tokens",str(self.max_tokens)]
            run=subprocess.run(args,stdout=subprocess.PIPE,text=True,encoding="utf-8",stderr=self.log or subprocess.DEVNULL,env=self.env,
                               timeout=int(self.cfg.get("timeout_s",300)),creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
            if run.returncode:raise VisionError("GLM vision encoder failed; see its engine log")
            manifest=Path(run.stdout.strip()).resolve()
            if not manifest.is_relative_to(out.resolve()) or manifest.name!="manifest.json":raise ValueError("invalid encoder output path")
            doc=json.loads(manifest.read_text(encoding="utf-8"));chunks=doc["chunks"]
            if doc.get("schema")!="glm-vision-manifest" or doc.get("version")!=1:raise ValueError("vision manifest version mismatch")
            image_chunks=[c for c in chunks if c["type"]=="image"]
            if len(image_chunks)!=1 or any(c["type"] not in ("image","text") for c in chunks):raise ValueError("unsupported GLM image chunks")
            c=image_chunks[0];n=int(c["n_tokens"])
            if c.get("positions_mode")!="linear" or int(c["n_positions"])!=n or int(c["width"])!=4096 or not 1<=n<=self.max_tokens:
                raise ValueError("GLM image positions/width/token limit mismatch")
            emb=Path(c["embedding_file"])
            if not emb.is_absolute():emb=manifest.parent/emb
            emb=emb.resolve()
            if not emb.is_relative_to(out.resolve()):raise ValueError("image embedding outside private bundle")
            if emb.stat().st_size!=32+n*4096*4:raise ValueError("invalid GVE1 size")
            with emb.open("rb") as f:
                hdr=struct.unpack("<8I",f.read(32));payload=f.read()
            if hdr!=(0x31455647,1,n,4096,0,0,0,0):raise ValueError("invalid GVE1 header")
            values=array.array("f");values.frombytes(payload)
            if sys.byteorder!="little":values.byteswap()
            import math
            if not all(math.isfinite(x) for x in values):raise ValueError("non-finite GLM image row")
            before=[];after=[];seen=False
            for c in chunks:
                if c["type"]=="image":seen=True
                else:(after if seen else before).extend(map(int,c["token_ids"]))
            entry=(n,payload,before,after);self.cache[key]=entry;self.cache_bytes+=len(payload)
            self._trim(pinned)
            return entry
        finally:
            import shutil
            shutil.rmtree(work,ignore_errors=True)

    def prepare(self,prompt,sources,tok):
        """Encode images and expand only exact GLM image triplets in prompt order."""
        begin=tok.encode("<|begin_of_image|>",parse_special=True)
        marker=tok.encode("<|image|>",parse_special=True)
        end=tok.encode("<|end_of_image|>",parse_special=True)
        if any(len(x)!=1 for x in (begin,marker,end)):raise ValueError("GLM image special tokens missing")
        raw=tok.encode(prompt,parse_special=True);ids=[];positions=[];payloads=[];k=0;i=0
        with self.lock:
            keys=[];new={}                     # hash every image first: the request's cached entries are touched
            for src in sources:                # and pinned before any new image can push them out
                key,data=self._encode(self._key_checked,src);keys.append(key)
                if key in self.cache:self.cache.move_to_end(key)
                else:new.setdefault(key,data)
            pinned=set(keys);uses=collections.Counter(keys);cap=self.max_positions
            # W91: the context check below, counted as images arrive (W89's early stop, in ids instead of bytes): an
            # image triplet of the prompt becomes n+2 ids, so ids = len(raw) + sum(n-1); exact for any request whose
            # markers match its images (any other request fails below anyway), so no passing request stops here
            total=len(raw)+sum((self.cache[key][0]-1)*uses[key] for key in uses if key not in new)
            try:
                if total>cap:raise _over_context(total,cap)
                hook=getattr(self.hooks,"progress",None) if new else None
                bound=total+sum((self.max_tokens-1)*uses[key] for key in new)   # W130: the most ids this prompt can have
                for j,key in enumerate(list(new)):  # one image's raw bytes at a time (each is dropped once encoded)
                    if hook:hook(bound,j,len(new))
                    data=new[key];new[key]=self._encode(self._encode_checked,key,data,pinned);data=None
                    total+=(new[key][0]-1)*uses[key]
                    if total>cap:raise _over_context(total,cap)
                encoded=[new[k] if k in new else self.cache[k] for k in keys]
            finally:self._trim()
            while i<len(raw):
                if raw[i:i+3]==begin+marker+end:
                    if k>=len(encoded):raise ValueError("literal image markers conflict with image input")
                    n,payload,before,after=encoded[k]
                    if before!=begin or after!=end:raise ValueError("projector/tokenizer image wrapper mismatch")
                    ids.extend(before);positions.extend(range(len(ids),len(ids)+n));ids.extend(marker*n);ids.extend(after)
                    payloads.append(payload);k+=1;i+=3
                else:ids.append(raw[i]);i+=1
            if k!=len(encoded):raise ValueError("GLM prompt/image count mismatch")
            if len(ids)>cap:raise _over_context(len(ids),cap)
            output=self.dir/("request-"+os.urandom(12).hex()+".gpi")
            try:
                with output.open("xb") as f:
                    f.write(struct.pack("<8I",0x31495047,1,len(ids),len(positions),4096,0,0,0))
                    f.write(struct.pack("<"+str(len(ids))+"i",*ids));f.write(struct.pack("<"+str(len(positions))+"i",*positions))
                    for data in payloads:f.write(data)
            except OSError as error:
                output.unlink(missing_ok=True)
                raise VisionError("cannot save prepared image input") from error
            return ids,output

    def close(self):
        self.cache.clear();self.temp.cleanup()
