"""Byte-preserving packing of the four inherited models, plus one new refinement network."""
from shared import *
import re, base64
import numpy as np

# 8 base-108 digits per 54 bits. 93 printable ASCII characters cost a byte each.
# A digit >=93 and the next digit together select one 2-byte UTF-8 character.
# Exclude quote, backslash, newlines, controls and Unicode format characters.
PLAIN=''.join(chr(i) for i in range(32,127) if i not in (34,92))
PAIR=''.join(chr(i) for i in range(161,2048) if chr(i).isprintable())[:15*108]
assert len(PLAIN)==93 and len(PAIR)==1620
DECODER='''
def _x_read(length,s):
    a=__PLAIN__
    b=__PAIR__
    table={ord(c):i for i,c in enumerate(a)}
    table.update({ord(c):chr(93+i//108)+chr(i%108) for i,c in enumerate(b)})
    digits=s.translate(table).encode('ascii')
    groups=(length*8+53)//54
    numbers=np.frombuffer(digits,dtype=np.uint8,count=groups*8).reshape(groups,8)
    x=np.zeros(groups,dtype=np.uint64)
    for i in range(7,-1,-1):
        x*=108
        x+=numbers[:,i]
    bits=np.unpackbits(x.astype('<u8').view(np.uint8).reshape(-1,8),axis=1,bitorder='little')[:,:54]
    return np.packbits(bits,bitorder='little').tobytes()[:length]
'''.replace('__PLAIN__',repr(PLAIN)).replace('__PAIR__',repr(PAIR))


def encode(blob):
    bits=np.unpackbits(np.frombuffer(blob,np.uint8),bitorder='little')
    bits=np.pad(bits,(0,(-len(bits))%54)).reshape(-1,54)
    nums=np.packbits(np.pad(bits,((0,0),(0,10))),axis=1,bitorder='little').view('<u8').ravel()
    digits=np.zeros((len(nums),8),np.uint8)
    for i in range(8):
        digits[:,i]=nums%108
        nums//=108
    assert not np.any(nums)
    data=digits.tobytes()+b'\x00'
    def stream():
        i=0
        while i<len(data)-1:
            v=data[i]
            i+=1
            if v<93:yield PLAIN[v]
            else:
                yield PAIR[(v-93)*108+data[i]]
                i+=1
    return ''.join(stream())


def encode_call(blob):
    s=encode(blob)
    assert decode(len(blob),s)==blob
    return '_x_read('+str(len(blob))+',"'+s+'")'


ns={'np':np}
exec(DECODER,ns)
decode=ns['_x_read']
PAT=r'(_W_B85(?:_light|_2|_3)? = )"""(.*?)"""'
PREFIX='_G4=_G4Network(_g4_read("""'
SUFFIX='"""))'


def template(base,large):
    check(base)
    original=base.read_text()
    before,rest=original.split(PREFIX)
    previous,after=rest.split(SUFFIX,1)
    assert base64.b85decode(previous)==(PREV/'evidence/network.xz').read_bytes()
    if large:
        # All arrays in the original policy remain bit-for-bit identical.
        def recode(m):
            return m[1]+encode_call(base64.b85decode(''.join(m[2].split())))
        before,n=re.subn(PAT,recode,before,flags=re.S)
        assert n==4 and before.count('raw = _g4_read(b85_str)')==1
        at=before.index('_W_B85 = ')
        before=before[:at]+DECODER+'\n'+before[at:]
        before=before.replace('raw = _g4_read(b85_str)','raw = b85_str')
        src=(PREV/'network.py').read_text()
        assert before.count(src)==1
        before=before.replace(src,network(9))
    return before,after


def network(n):
    return (PREV/'network.py').read_text().replace('in range(12)]',f'in range({2*n})]').replace(
        'in range(6)]',f'in range({n})]')


def assemble(parts,name,raw):
    before,after=parts
    code=('_G4=_G4Network('+encode_call(raw)+')' if name=='X3' else
          PREFIX+base64.b85encode(raw).decode()+SUFFIX)
    hdr=f'# Genesis-{name}. New refinement weights only. Search and original Orbit tensors from G4.\n'
    return (hdr+before+code+after).encode()


def validate(base,data):
    src=data.decode()
    orig=base.read_text()
    assert src[src.index('_G4_COEF=np.array('):]==orig[orig.index('_G4_COEF=np.array('):]
    assert src.endswith((PREV/'planner.py').read_text())
    assert (PREV/'value.py').read_text() in src
    compile(data,'Genesis-X.py','exec')
    return dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),base=G4,
                planner=digest(PREV/'planner.py'),valuation=digest(PREV/'value.py'))


def build(base,folder,name,dest):
    assert name in ARCH and base.resolve()!=dest.resolve()
    raw=(folder/'network.xz').read_bytes()
    data=assemble(template(base,name=='X3'),name,raw)
    assert len(data)<10_000_000
    info=dict(**validate(base,data),network=digest(folder/'network.xz'))
    if (folder/'delivery.json').exists():assert info==read(folder/'delivery.json')
    dest.write_bytes(data)
    return info


if __name__=='__main__':
    name=sys.argv[1]
    base,folder,dest=map(Path,sys.argv[2:5])
    print(build(base,folder,name,dest))
