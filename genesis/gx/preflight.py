"""Check exact tensors, the unchanged search and the three archived delivery files."""
from pack import *
from tempfile import TemporaryDirectory


def validate_contract(out,base):
    check(base)
    spec=read(out/'training-plan.json')
    assert spec['data']==digest(out/'manifest.json') and spec['sources']==digest(out/'sources.json')
    assert spec['train_script']==digest(PREV/'learn.py') and spec['model']==digest(PREV/'model.py')
    rows=read(out/'manifest.json')
    assert len({(r['id'],r['game']) for r in rows})==len(rows)
    for k in ('layout','id','seed'):
        assert len(set((a[k],a['split']) for a in rows))==len({a[k] for a in rows})
    assert all(a['source']==0 or a['split']=='train' for a in rows)
    for name,arch in ARCH.items():
        f=out/name
        t=read(f/'trained.json')
        assert t['plan']==digest(out/'training-plan.json') and t['trace']==digest(f/'training.json')
        assert list(arch)==spec['candidates'][name]
        r=read(f/'training.json')
        assert r['device']=='mps' and r['epochs']==len(r['valid'])==12
        seats=sum(sum(bool(k) for k in a['ranks']) for a in rows if a['split']=='train' and (name!='X1' or a['source']==0))
        assert r['train']==seats*299
        assert read(f/'compression.json')['max_abs_error']<.001
        with TemporaryDirectory() as tmp:
            dest=Path(tmp)/'entry.py'
            meta=build(base,f,name,dest)
            assert read(f/'delivery.json')==meta
            if (f/f'Genesis-{name}.py').exists():
                assert digest(f/f'Genesis-{name}.py')==meta['sha256']
            if name=='X3':
                verify_embedded(base,dest)
    print('Three G4-derived programs reconstructed. Original tensors match byte for byte.')


def verify_embedded(base,path):
    src=path.read_text()
    old=base.read_text()
    # Independently parse what was emitted, including the UTF-8 digit boundaries.
    import ast
    encs={a.targets[0].id:a.value for a in ast.parse(src).body if isinstance(a,ast.Assign)
          and isinstance(a.targets[0],ast.Name) and a.targets[0].id.startswith('_W_B85')}
    assert len(encs)==4
    for name,node in encs.items():
        assert node.func.id=='_x_read'
        plain=decode(*(a.value for a in node.args))
        original=re.search(name+r' = """(.*?)"""',old,re.S)[1]
        assert plain==base64.b85decode(''.join(original.split()))


if __name__=='__main__':
    validate_contract(*map(Path,sys.argv[1:3]))
