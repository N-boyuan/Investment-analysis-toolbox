"""从组合实验 CSV 生成单文件报告，不使用第三方网络资源。"""
import json
from pathlib import Path
import pandas as pd


def period(root):
    def records(name):
        return pd.read_csv(root/(name+'.csv')).to_dict('records')
    nav = pd.read_csv(root/'nav.csv')
    curves = ['kronos_timed','kronos_matched','kronos_full','pool_timed','guard_timed','blend_timed']
    offsets = pd.read_csv(root/'offsets.csv')
    pivot = offsets.pivot(index='strategy',columns='offset',values='total')
    return dict(meta=json.loads((root/'period.json').read_text(encoding='utf-8')),
                summary=pd.read_csv(root/'summary.csv',index_col='strategy').to_dict('index'),
                shifts=pivot.to_dict('split'),dates=nav.day.tolist(),
                curves={k:nav[k].round(7).tolist() for k in curves},costs=records('costs'),
                groups=records('deciles'))


def build(root):
    report = {key:period(root/key) for key in ('primary','early')}
    page = Path(__file__).with_name('template.html').read_text(encoding='utf-8-sig')
    payload = json.dumps(report,ensure_ascii=False,allow_nan=False).replace('<',r'\u003c')
    target = root/'report.html'
    target.write_text(page.replace('__EXPERIMENT_DATA__',payload),encoding='utf-8')
    print(target)
