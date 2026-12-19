"""One-shot fresh map check of the single recipe selected by all three folds."""
from pathlib import Path
from multiprocessing import Pool
import sys, json
from matched96 import one, init96

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    folds=json.loads((root/'folds.json').read_text())['0.3/greedy']
    assert [row['training_best_arm'] for row in folds]==[2,2,2]
    jobs=[('holdout96',i,s,2) for i in range(24) for s in (0,1)]
    with open(sys.argv[2],'x') as out, Pool(7,initializer=init96,initargs=(sys.argv[1],)) as pool:
        for i,row in enumerate(pool.imap(one,jobs),1):
            out.write(json.dumps(row)+'\n')
            out.flush()
