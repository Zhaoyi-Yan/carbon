"""Serial isolated measurements on identical 299 decisions, no opponent process."""
import json
import sys
import subprocess
from pathlib import Path

HERE=Path(__file__).parent


def sweep(folder, v2):
    table=[]
    for agent, budget in [(v2,None)]+[(folder/'Genesis-G2.py', n) for n in (4,16,None,128,256,512)]:
        cmd=[sys.executable,str(HERE/'profile_memory.py'),str(folder/'fixture.jsonl'),'--strategy',str(agent)]
        if budget:
            cmd+=['--budget',str(budget),str(budget//2)]
        table.append(json.loads(subprocess.check_output(cmd)))
    (folder/'memory.json').write_text(json.dumps(table,indent=2)+'\n')
    for result in table:
        print(result['strategy'], result.get('override'), round(result['end']['peak_mib'],1),
              round(result['mean_ms'],2),round(result['max_ms'],2),result['slow'])


if __name__=='__main__':
    sweep(Path(sys.argv[1]),Path(sys.argv[2]))
