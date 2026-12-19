"""Read saved public match index and fetch only missing, complete game summaries."""
import argparse
import json
from pathlib import Path
import subprocess
import time
from review import dump, summarize_game


def get(url):
    result=subprocess.check_output(['curl','-fsSL','--max-time','20','--retry','2',url])
    time.sleep(2.2)
    return json.loads(result)


def collect(work, index):
    result=[]
    for job in json.loads((work/index).read_text())['matches']:
        path=work/(job['id']+'.json')
        if not path.exists():
            url=f"https://117.72.210.134/api/summary/{job['id']}/{job['game']}"
            data=get(url)
            while data['next_events_offset'] is not None:
                new=get(url+f"?events_offset={data['next_events_offset']}")
                assert new['events_offset']==len(data['events'])
                data['events'].extend(new['events'])
                data['next_events_offset']=new['next_events_offset']
            path.write_text(json.dumps(data))
        g=json.loads(path.read_text())
        result.append(summarize_game(job,g))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('index')
    p.add_argument('output')
    args=p.parse_args()
    dump(args.output,collect(args.work,args.index))
