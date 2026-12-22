from common import *


def protocol():
    return dict(baseline_commit='e013b3b24350277eb0c764245ee7f921ec89cb84',value=FROZEN,
        forecast_policy=K,seed=SEED,rollout=6,decision_at=20,orientations=8,
        previous_split=sha(BASE/'split.json'),legacy_pairs=sha(BASE/'decisions.jsonl.gz'),
        extra={path.name:sha(path) for path in [ONLINE,EXTRA]},folds=sha(OUT/'roots.json'),
        source={p:sha(HERE/p) for p in ['common.py','behavior.py','adapt.py','simulate.py','plan.py']},
        opponent='train and validation games only, one held-out test pass and worker-only corrections',
        primary_opponent='held-out six-turn location multiclass Brier with separate death token; lower is better',
        secondary_opponent='first move accuracy, six-turn team margins in cash, cargo, pressure and traced receipts',
        variants=['A original','B revised opponents','C paired score','D both'],
        primary_pair='realized cash-margin gain at +20 vs preserving original, choose alternate if strict > 0',
        pair_fit='MPS regularized linear Bradley-Terry residual over cash6 plus frozen net14. No bias. '
                 'Train exclusively on A rollouts for C and D. Three train folds, one validation, one test, rotate five times. '
                 'External: equal mean of the five frozen scores, independent 45 historical G4 loss forks, no tuning.',
        criteria='Report signed effects and seed-cluster intervals. No in-game changes or promotion.')
if __name__=='__main__':
    check()
    write(OUT/'roots.json',[m for m,*_ in load_pairs()])
    write(OUT/'protocol.json',protocol())
