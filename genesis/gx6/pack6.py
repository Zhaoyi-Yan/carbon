"""Replace only native value tensors in X4-E's compressed streams. No runtime code changes."""
from source6 import *
import base64
import lzma
import struct
import numpy as np

VALUE = {p+'.'+suffix for p in ('v_conv','v_fc1','v_fc2','cd_fc1','cd_fc2')
         for suffix in ('weight','bias')}


def repack(text, weights):
    data = lzma.decompress(base64.b85decode(text))
    count, = struct.unpack_from('<H', data, 0)
    entries = []
    offset = 2
    changed = set()
    assert set(weights)==VALUE
    for _ in range(count):
        start = offset
        kl, kind, dim = struct.unpack_from('<BBB', data, offset)
        offset += 3
        name = data[offset:offset+kl]
        key = name.decode('ascii')
        offset += kl
        shape = struct.unpack_from('<'+'H'*dim, data, offset)
        offset += 2*dim
        size = int(np.prod(shape))
        offset += (2*size, size, 4*size, 3*((size+3)//4))[kind]
        if key in VALUE:
            v = weights[key].astype('<f2')
            assert v.shape == shape and np.isfinite(v).all()
            entries.append(struct.pack('<BBB',kl,0,dim)+name+
                           struct.pack('<'+'H'*dim,*shape)+v.tobytes())
            changed.add(key)
        elif key.removesuffix('__scale') not in VALUE:
            entries.append(data[start:offset])
    assert offset == len(data) and changed == VALUE
    return base64.b85encode(lzma.compress(struct.pack('<H',len(entries))+b''.join(entries),preset=6)).decode()


def build(base, folder, target):
    assert sha(base) == BASE
    text = base.read_text()
    hashes = {}
    for name in NETS:
        f = folder/(name+'.npz')
        assert sha(f) == read(folder/(name+'-training.json'))['weights']
        prefix = '_W_'+name.upper()+' = "'
        assert text.count(prefix) == 1
        start = text.index(prefix)+len(prefix)
        end = text.index('"', start)
        with np.load(f,allow_pickle=False) as z:
            payload = repack(text[start:end], z)
        text = text[:start]+payload+text[end:]
        hashes[name]=sha(f)
    data = ('# Genesis-X6. Value-only fine tuning of both X4-E networks on Apple MPS.\n'
            '# Public games of Yig-v2 (Cthulhu) and top-ten opponents via JUZI1/carbon-league-replays.\n'
            '# X4-E and KunlunCarbon2026 credits below. Unmodified search and policy tensors.\n'+text).encode()
    compile(data, str(target), 'exec')
    assert len(data) < 10_000_000
    if target.exists():
        assert target.read_bytes() == data
    else:
        target.write_bytes(data)
    return dict(parent=BASE, sha256=sha(target), bytes=len(data), networks=hashes, storage='native float16')


def check(base, folder, target, fixture):
    old = module(base)
    new = benchmark.load_strategy('x6_rebuilt',target,source=target.read_bytes())
    # Compare the exact two networks on identical observations, not the final
    # decisions which are supposed to change after search.
    with fixture.open() as stream:
        _,cfg = json.loads(next(stream))
        frames = [json.loads(line) for line in stream]
    xs = []
    tracker = old.ExactMapTracker(0,cfg)
    prev = None
    for ob in frames:
        est = tracker.update(ob)
        if ob['step'] % 13 == 0:
            st = old.SimState.from_obs(ob,est,prev)
            xs.append(old.encode_state_v10(st,0,known_mask=old._ONES_KNOWN,cfg=cfg))
        prev = ob
    result = {}
    for name in NETS:
        attr = '_NET_'+name.upper()
        a,b = getattr(old,attr), getattr(new,attr)
        assert set(a.w) == set(b.w)
        with np.load(folder/(name+'.npz'),allow_pickle=False) as z:
            for k in a.w:
                if k in VALUE:
                    np.testing.assert_array_equal(z[k].astype('<f2').astype('f4'),b.w[k])
                    assert not np.array_equal(a.w[k],b.w[k])
                else:
                    np.testing.assert_array_equal(a.w[k],b.w[k])
        inp = np.stack(xs)
        before, after = [v.forward(inp,need_carbon=True) for v in (a,b)]
        for j in (0,1,2,3,7):
            np.testing.assert_array_equal(before[j],after[j])
        delta = [float(np.mean(abs(before[k]-after[k]))) for k in (4,5,6)]
        assert min(delta)>0 and np.isfinite(delta).all()
        result[name] = dict(unchanged=len(a.w)-len(VALUE), replaced=len(VALUE),
                            value_shifts=delta, policy_and_carbon_exact=True)
    return dict(sha256=sha(target), fixture=sha(fixture), samples=len(xs), nets=result)


if __name__ == '__main__':
    base, folder, target = map(Path,sys.argv[1:4])
    item = build(base,folder,target)
    if len(sys.argv)>4:
        save(folder/'delivery.json',item)
        save(folder/'checks.json',check(base,folder,target,Path(sys.argv[4])))
    print(item)
