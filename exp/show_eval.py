# Run inside the Colab cell after exp/run_posttrain_nodrive.sh: prints the scores and embeds the demo sentences as players
# (shipped v3 next to every DPO checkpoint), so the results stay readable in the saved notebook after the runtime is gone.
import json, glob, os
from IPython.display import Audio, HTML, display
E = '/content/posttrain/eval'
res = json.load(open(f'{E}/eval.json'))
print('EVAL_JSON ' + json.dumps(res))
names = list(res)
for i in range(6):
    display(HTML(f'<h4>sentence {i}</h4>'))
    for n in names:
        w = f'{E}/wav/{n}_{i}.wav'
        if os.path.exists(w): display(HTML(f'<b>{n}</b>')); display(Audio(w))
