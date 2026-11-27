"""GLM glm4 byte BPE, matching the pack's llama.cpp tokenizer (no BOS/EOS).

Unicode L/N classification is frozen to the oracle's unicode-data.cpp, rather
than the Python/regex Unicode version. Only UTF-8 encodable Python str is input.
"""
from __future__ import annotations

import base64
from bisect import bisect_right
import codecs
from functools import lru_cache
import heapq
import json
from pathlib import Path
import struct
import zlib

# The frozen Unicode classification data is derived from llama.cpp:
# MIT License
# Copyright (c) 2023-2026 The ggml authors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

try:
    import regex as _re
except ImportError:
    import re as _re

GLM4_PATTERN = (
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
# Matching happens on one ASCII classification character per original codepoint.
# Thus re's ASCII classes also give exact splits when regex is unavailable.
_CLASS_PATTERN = (
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\nA-Za-z0-9]?[A-Za-z]+|[0-9]{1,3}"
    r"| ?[^\sA-Za-z0-9]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_SPLIT = _re.compile(GLM4_PATTERN if _re.__name__ == 'regex' else _CLASS_PATTERN,
                     _re.ASCII if _re.__name__ == 're' else 0)
_WHITESPACE = frozenset([9, 10, 11, 12, 13, 32, 0x85, 0xA0, 0x1680,
                        *range(0x2000, 0x200B), 0x2028, 0x2029, 0x202F,
                        0x205F, 0x3000])

# Filled below: compressed (start:uint32, category:uint8) transitions, with
# category 4=L, 2=N, 0=other, extracted from the CPU oracle. No runtime source
# tree dependency. unicode-data.cpp copyright/license: llama.cpp, MIT.
_UNICODE_DATA = (
    "c-k%53z(L3-Uslzr>CNW&Ifezs_n4ou!)^i6DmTU>`Dh}v^G|+njFKM9uk^VBYW|#RXa}AOqQ9c9MWO5q_^E=B<f1m6v9SECCp5E"
    "e;?O&UGu#@zu*5pJoov&uaYGG^^Lz&4h@UH^hCOr?xqr2MdhYjLu>V3qF43SDPL2rS8k#Ty`8j+zNa5(b1HI6M0z__(P#7(eN6}H"
    "8_KUAx-BBPoo3NpbPvs;EImLE(nGX>9;St~h@Pfr=qP<p_oYJx5$V1SLj5ArSJ8NyKzTHuD(L`yLx-tr!_XxSO&5{6k*4eA(@fey"
    "@6!kL8GTL%soHEcbWHC!C5=KYBGN6X74@adXgQTpIaNfYwkZ!NkI+%7p;}5#2(^nyPN7q&8+E6i)QfUyJmt|e%BP2DJ}ssq+D7RU"
    "<1Z&78B9YcLt|(hO`)j~seGELcQ4JOg|wI+p+~8hN~ny=X*In>>u3XQq_^oE+C%@Mk7*z6x87>yA>|Qe4b|x#qXvybO(K%!)RJ0L"
    "FX~PGs6P#$v*{c<mvU%4T|<*-GEHr4qv>Y7+h`swqQ$g?9;IR`p)x9`HMEx2(FWQ`mGmxE(LUO5ZPoOnUJW&95^C1OwoyxJO}(f$"
    "^`rhYfX=2I8cajzYMMloX$nnkV%un@-p$Hc%DKw>X&x=0Mf3<Qp~vV?^k;gKmeMjRqG#wiT1l(u1zJay^e*kU-ow<OsZEVYPNJ67"
    "ih5CR%AvtDgvQZCx`rlE9!;UCO>H2}qB)c`dN0kRg|vtsp(RvICA5at(mL8e8|fqZn5t+W?YE9<`d05SrJMO{W{apLwW2{Zn1;}3"
    "x}1JXSJAkL)MVup<y7UJbeCS1=F#Ky1eMcjT2C8jBUR8_wBJ&ysoqJ>oRge6G=OqxBxNE}6X;&OxpY6xqX%dKJxtHibF`dRP#Kle"
    "8rnb`se<05E%X*uTH9{gqgO>q^H9C!?#~ga0hFtE5nW6-(L=P5k`|#~MkGTiHzGAknNg0V2{ehWr784#x}K)fOuCKkqeZls3N7ym"
    "D$?6RZ_!rzC%sLTR7-VqajVd%i1cX6&{Z^!#?u6vM0qry3TP1(QW=%gOY{nDq6&JQHq#c`N;_#6wQTLIYwh_#9cUu`AtE)KvU-J7"
    "L`Ufd`ibhbv9sHSX0&ta(Y^F%Dxw2)Fe3G>@<(OTKGZ5A=|cS}m#&~Zx{0RKOv=(4+DW@;4}C;c5vhMuHPujy4xv*zI7=eZcT$$-"
    "(SuY>CA5l4=_n;9hq^>0BO+26<#c5}-9}k@o=RyORhsxiN=}Jh`%|o(uB2>4s(=dV30h%vB{ewJr52G4r^_gFs!NUL>ODm-P^p1+"
    "v|lgj80yy1PVDH+rpxp)$_aFjUY6!lA-zT$sDi$vujwEiq3`H>s-ap+I+>#rb#~@-appv%J5yI0K^M_z%Fs9(PZMY&T}{`}B$`b3"
    "P?pxxOSFMD(k9wWZ_*a}Csoo8`hfOO6@5*I=sP+}$0)yR?3|fhJ>MddTa|aw9KEcvKv}3<N~zOA^&^r-bOJS|Hq@5d(aF@Ax>0xf"
    "1@)kw)Qfu4S=5Je=se1$;WUay)8&+jNX=EwqXNCWZlNb5l7Cau-RpFZ&>wp^MrU{dk4O&CH*|=O(6NZrPn4V)y<bEmJ*X$0NoP@C"
    "x`Ad;K4s}~Dxwv%l3t`zdYN9KO;kZ|(N=ngDrqO}qK~Q1Szd|Ha#h5~OS(}+>I9!Lr%`X}XJ8<mt2anFSUHRyr=?UxPf;z^QPR(n"
    "`&kF|qs6o&BJ~&*=~YlQCH<Y*{jHoXq703pJjzl5l~DyH11#k-8tqZ^tnGc)y_1sXya6nCtBOc>U2gGohF&hspgFXRifF&-s+H|m"
    "m@OjtFPcva=<ifX+vz>pLGROUIz*|Jq52W&hSZ3fP*Xac`bMM%Qm)>ubRVsuN~62!klqheOLcUNj#E+`(={%3h80^Vjifx9P50Ak"
    "dWR~_v0GWC{EYTfwSgKsUi_c$*K{u*vAJ{sT}YQwro{b^^7QVYyXbDZhf1l8%4sdVOs~>Ls-V|tGyRP|q<>Kr9iT(>9o1XqwDnbe"
    "A~mO$)SkLh59&#Ms4q>VtLa9{r%$MQm5u)SEB$$IRX)5+ce<G9?^O5m$M}yPR5j+Uail4!^;>Fv8&C)8M4hP%^`hQ%4xLMbX$TFa"
    "TsogFpy4!v%IQ5Ca?Bn-=5>LV&{nFZI?Dga<MSssC^|+hj(biYcXc24`b)!TB2A@Dw3)WjHmaoUw2OArM-+QMNjHs1no$qxNrUJ-"
    "8bU*9G-YTKWvP}L)vFh8mJvxV-AM)XFlAFQ-O`Aph~A~W5ve*#>PN3@M5<dva;9>a@_ZUaml((>Z>KCRqau2Pwo)a%YmN^nUVCG@"
    "wCN&JB~+@ngLY9JB@IG7Ba*&!9p%&A^gpzK9;Qd>kMtNlPEXS_R8FgD9lb^yC}|ivr;$ArkseEVbOUAS0eX<isGMG-<b+Veh~xx1"
    "ks8xLI){Eu=h0vqN@HnUL@G~thw@HkR{0m@3S}u(=^dscbd+k1CMQPOE+W-2BI&Bkp)9>Z>y2(yR#2thc1jvYuU<sbg4$49>Od#c"
    "K+26sT}*j;vz2p{S>;k?k+MR$mHv-DqXR~(DQRMPO)QVb(zqrzUwMmimNKhcqAXUHQqnYf7dN#^T1^#nm};8Zm}XISYvwG8Naax8"
    "Nq*@`W{XIdP$`vD(md2DBGrR>Ha9PgpfLunq<p>msFdC`@DF8`@_VY^B6My<az#WcpJwXaLbuWFG?z-LlD?#BbJS4%mM-y#WMD)p"
    "moC&BP9y0e%Fr!zJKaHZX*Io0Z&IbD>{foL+(RGHUIX7z(kgnbB9hj01`VZQl%)shA(~GGw1^hdGWrV@Qz?B+)vat6HE12ZW)Vqq"
    "YDulB7xkuo)Sm{>*_1<rX$WO#3|&K0C}|TqyN#Vgmry1mHGwAUO`$B6(i^me-lDBkX^!1LPuDhjFSd2}p*@te3-xX1P|$G7w6hM%"
    ">aC(z=vAsPx{Z?d(L1%h^C}{B9_8wdq@;sA-ogEksv=T{mB*EhP7a+Ik#0;)sSUNI_SAv;(oo8!VRSxaPWB_INN**T(7Uvk_R%Nw"
    "DJ7@4A4DWg=vS0OgD68|=xQpUrL>Gn=|@UBx(Rl46Qn+rOT#D=k-CX))+?l>lkM%~21<>o3H759G?Fr%Y!T(@O{MGU4|F3H(Erk("
    "sK^{8RMpwtA|gq33Du8?k7B1IwW0x(>0%vJs#iu8dhb)xHF{5+PTit6qnlG8B7I@^P+_0Yw|$KEbz}xO9s~S(N-m@kbc092jrL1K"
    "dNSojq;8~qy-if1w~Z?G4pK7BlBb!ME~LyfznLb|6#AXfSu~ppf1YD{C>xP_e7Z%=aLvrH02)J&QV~_rKKg_{r6fP}!-Mot=!1u8"
    "p~Jn<75`%BNJR1-)zL9JPDyF#^fK3ZnUjk$^c%X8#?p0k1Lad)xp~)zrmfeb*_5UER7g)y#rD{?9ozkSIzoBxdE<G{Qg+02S4Jdb"
    "X(=tEB6^yhq337?71Lko1zJb1(R$iIZ_u06@O^Ju5$Pt>jM`E=>O`F>hX&D5%BA5nf=1FP8bepm@()5QBhs(aX8Mr!P%YI_+nv_7"
    "(>;*}(&dz)8I(`+sep>9g#Jcv&_C$yogS&X?6r@h*Cit9PQRqSRiWusM)!u!-0MAuhEQ%qY7~vuyPOL5g<ja_7|~Z$z0VVZDnHfx"
    "RPR$gs`@;7pGPEL&{y;|eM8lBoRTj*?!ItG|H9i1C11KUB9cq!Qp$YkBB7aIg`ST{{z|1(Mr*0w*P*i_l0Gzql7q37^g+)u>Pn~4"
    ">C}z7QxED%z35jofX<~~Qw|NH^XPoKfJV|qbTN&hOXyO%j50KaenY>dE9oj4N8@P%O{A;o8k$6tDUYtD-_dpSd%B*c(SOq|bSurG"
    "J83rELvtug1+;*kq^IavdX7qH6|JY_+t{bgzI6m^9qC%VIMdQq%l#MXicrqWq1=dc=T|~qBhpX59V(4T?>!Kzj)*NX#}B5fp`?D?"
    "&05#@rVuJUy?&DXKftS&)&"
)
_TRANSITIONS = tuple(struct.iter_unpack('<IB', zlib.decompress(base64.b85decode(_UNICODE_DATA))))
_STARTS = tuple(row[0] for row in _TRANSITIONS)
_CATEGORIES = tuple(row[1] for row in _TRANSITIONS)


@lru_cache(maxsize=8192)
def _class_char(char: str) -> str:
    point = ord(char)
    if point < 128:
        return char
    if point in _WHITESPACE:
        return '\v'
    category = _CATEGORIES[bisect_right(_STARTS, point) - 1]
    return 'a' if category == 4 else '0' if category == 2 else '!'


def pretokenize(text: str) -> list[str]:
    """Return the original substrings; merges cannot cross these boundaries."""
    classified = ''.join(map(_class_char, text))
    return [text[m.start():m.end()] for m in _SPLIT.finditer(classified)]


def _byte_alphabet() -> tuple[tuple[str, ...], dict[str, int]]:
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    mapping = {b: chr(b) for b in visible}
    for b in range(256):
        if b not in mapping:
            mapping[b] = chr(256 + len(mapping) - len(visible))
    alphabet = tuple(mapping[b] for b in range(256))
    return alphabet, {char: b for b, char in enumerate(alphabet)}


_BYTE_ENCODER, _BYTE_DECODER = _byte_alphabet()


class GlmTokenizer:
    def __init__(self, tokens: list[str], merges: list[str], token_types: list[int],
                 metadata: dict):
        if metadata['model'] != 'gpt2' or metadata['pre'] != 'glm4':
            raise ValueError('This tokenizer requires model=gpt2, pre=glm4')
        if len(tokens) != len(token_types) or len(tokens) != metadata['vocab_size']:
            raise ValueError('Inconsistent vocabulary size')
        self.tokens = tuple(tokens)
        self.token_types = tuple(token_types)
        self.vocab = {token: i for i, token in enumerate(tokens)}
        if len(self.vocab) != len(tokens):
            raise ValueError('Duplicate vocabulary entries')
        self.eog_ids = frozenset(metadata['eog_ids'])
        self.special_ids = dict(metadata['special_ids'])
        self.special_tokens = {s: i for i, s in enumerate(tokens)
                               if token_types[i] in (2, 3, 4)}
        self._special_order = sorted(self.special_tokens,
                                     key=lambda s: len(s.encode('utf-8')), reverse=True)
        self.ranks = {}
        for rank, merge in enumerate(merges):
            pos = merge.find(' ', 1)
            pair = (merge[:pos], merge[pos + 1:]) if pos >= 0 else ('', '')
            # llama.cpp emplace keeps the first rank for duplicate pairs.
            self.ranks.setdefault(pair, rank)
        self._pieces = tuple(self._make_piece(i) for i in range(len(tokens)))
        # Instance-local bounded cache, safe to share between server requests.
        self._bpe = lru_cache(maxsize=8192)(self._bpe_word)

    @classmethod
    def from_pack(cls, pack_dir: str | Path) -> 'GlmTokenizer':
        pack = Path(pack_dir)
        if pack.name == 'tokenizer':
            pack = pack.parent
        model = json.loads((pack / 'glm_model.json').read_text(encoding='utf-8'))
        load = lambda name: json.loads((pack / 'tokenizer' / name).read_text(encoding='utf-8'))
        return cls(load('tokens.json'), load('merges.json'), load('token_type.json'),
                   model['tokenizer'])

    def _make_piece(self, token_id: int) -> bytes:
        if self.token_types[token_id] in (2, 3, 4):
            return self.tokens[token_id].encode('utf-8')
        if self.token_types[token_id] != 1:
            return b''  # llama.cpp suppresses UNUSED and unsupported BPE types
        return bytes(_BYTE_DECODER[c] for c in self.tokens[token_id])

    def _bpe_word(self, word: str) -> tuple[int, ...]:
        # glm4 sets ignore_merges=true, unlike chatglm-bpe and Qwen.
        if word in self.vocab:
            return (self.vocab[word],)
        symbols = list(word)
        count = len(symbols)
        prev = [i - 1 for i in range(count)]
        nxt = [i + 1 for i in range(count)]
        nxt[-1] = -1
        queue = []

        def add(left, right):
            if left < 0 or right < 0:
                return
            rank = self.ranks.get((symbols[left], symbols[right]))
            if rank is not None:
                heapq.heappush(queue, (rank, left, right, symbols[left] + symbols[right]))

        for i in range(1, count):
            add(i - 1, i)
        while queue:
            _, left, right, joined = heapq.heappop(queue)
            if not symbols[left] or not symbols[right] or symbols[left] + symbols[right] != joined:
                continue
            symbols[left] = joined
            symbols[right] = ''
            nxt[left] = nxt[right]
            if nxt[right] >= 0:
                prev[nxt[right]] = left
            add(prev[left], left)
            add(left, nxt[left])
        return tuple(self.vocab[s] for s in symbols if s)

    def encode(self, text: str, parse_special: bool = True) -> list[int]:
        text.encode('utf-8')  # reject lone surrogates even inside a special fragment
        # Partition in decreasing special-token length, like llama.cpp. Unlike a
        # simple leftmost regex, this also handles overlapping spellings.
        fragments: list[str | int] = [text]
        for special in self._special_order:
            token_id = self.special_tokens[special]
            if not parse_special and self.token_types[token_id] in (2, 3):
                continue  # USER_DEFINED tokens remain special, even in this mode
            parts = []
            for fragment in fragments:
                if isinstance(fragment, int) or special not in fragment:
                    parts.append(fragment)
                    continue
                split = fragment.split(special)
                for index, raw in enumerate(split):
                    if index:
                        parts.append(token_id)
                    if raw:
                        parts.append(raw)
            fragments = parts
        result = []
        for fragment in fragments:
            if isinstance(fragment, int):
                result.append(fragment)
            else:
                for word in pretokenize(fragment):
                    encoded = ''.join(_BYTE_ENCODER[b] for b in word.encode('utf-8'))
                    result.extend(self._bpe(encoded))
        return result

    def token_bytes(self, token_id: int, *, skip_special: bool = False) -> bytes:
        if not isinstance(token_id, int) or not 0 <= token_id < len(self.tokens):
            raise ValueError(f'Invalid token id: {token_id!r}')
        # Match llama_token_to_piece(special=false): user-defined tags are visible.
        if skip_special and self.token_types[token_id] in (2, 3):
            return b''
        return self._pieces[token_id]

    def decode(self, ids, *, errors: str = 'replace', skip_special: bool = False) -> str:
        return b''.join(self.token_bytes(i, skip_special=skip_special) for i in ids).decode('utf-8', errors)

    def stream(self, *, errors: str = 'replace', skip_special: bool = False) -> 'GlmDetokenizer':
        return GlmDetokenizer(self, errors=errors, skip_special=skip_special)


class GlmDetokenizer:
    """Per-request incremental UTF-8 decoder. Call finish() once at EOG/end.

    push() buffers incomplete bytes (at most three), but emits complete preceding
    characters immediately. finish() replaces a truncated sequence by default;
    errors='strict' raises. A completed stream cannot accept more tokens.
    """
    def __init__(self, tokenizer: GlmTokenizer, *, errors='replace', skip_special=False):
        self.tokenizer = tokenizer
        self.skip_special = skip_special
        self._decoder = codecs.getincrementaldecoder('utf-8')(errors=errors)
        self._finished = False

    def push(self, token_id: int) -> str:
        if self._finished:
            raise RuntimeError('Stream already finished')
        return self._decoder.decode(self.tokenizer.token_bytes(token_id, skip_special=self.skip_special), final=False)

    def finish(self) -> str:
        if self._finished:
            return ''
        result = self._decoder.decode(b'', final=True)
        self._finished = True
        return result
