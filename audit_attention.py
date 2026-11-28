"""Independently check group MM operands, row fan-out and consumption by attention."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper
from replay import LINE, ROW, PACKET, write_table


def main():
    p=argparse.ArgumentParser()
    p.add_argument('capture',type=Path)
    p.add_argument('replay',type=Path)
    a=p.parse_args()
    m=json.loads((a.capture/'manifest.json').read_text())
    assert m['mode'] in ('slots','matched')
    packets=np.memmap(a.replay/'dma.bin',dtype=PACKET,mode='r')
    stages=list(csv.DictReader((a.replay/'kernels.csv').open()))
    offsets=packets['stage'].searchsorted(np.arange(len(stages)+1))
    stage=0
    report=[]
    for step in m['steps']:
        length=step['pos']+1
        body=m['length']
        pitch=(m['capacity'] if m['mode']=='slots' else length)*ROW
        bases=step['output_bases']
        source={}
        scratch={}
        direct=set()
        for key in step['kernels']:
            g=onnx.load(a.capture/key/'tile_graph.onnx').graph
            attrs=json.loads((a.capture/key/'attribute.json').read_text())['address_info']
            seg=packets[offsets[stage]:offsets[stage+1]]
            stage+=1
            def lines(name,write):
                return set(np.unique(seg['addr'][seg['op']==2*int(name[3:])+write]).tolist())
            for arg,base in attrs.items():
                if g.name!='copy' and base in scratch:
                    row=scratch[base]
                    row['consumed'].update(lines(arg,0))
                    if row['consumed']==row['expected']:
                        row['consumer']=key
                        del scratch[base]
                for j,b in enumerate(bases):
                    if not b<=base<b+2*pitch:
                        continue
                    group,relative=divmod(base-b,pitch)
                    actual=lines(arg,0)
                    if not actual:
                        continue
                    if relative==0 and 'mm' in g.name:
                        assert actual==set(range(base,base+body*ROW,LINE)), (key,group,j,'body')
                        direct.add((j,group))
                        continue
                    token=relative//ROW
                    assert relative%ROW==0 and body<=token<length and g.name=='copy', (key,g.name,j,relative)
                    assert actual==set(range(base,base+ROW,LINE))
                    stores=[n for n in g.node if n.op_type=='store_node']
                    meta={x.name:helper.get_attribute_value(x) for x in stores[-1].attribute}
                    name=meta['torchsim_base_addr'].decode()
                    dst=attrs[name]
                    assert lines(name,1)==set(range(dst,dst+ROW,LINE))
                    tag=j,group,token
                    if tag not in source:
                        assert dst not in scratch
                        info=dict(tensor=('K','V')[j],group=group,token=token,cache_row_base=base,
                                  temp_base=dst,copy_stages=[],consumed=set(),expected=set(range(dst,dst+4*ROW,LINE)))
                        source[tag]=info
                        scratch[dst]=info
                    info=source[tag]
                    assert dst==info['temp_base']+len(info['copy_stages'])*ROW
                    info['copy_stages'].append(key)
        assert direct=={(j,g) for j in range(2) for g in range(2)}
        assert not scratch and set(source)=={(j,g,t) for j in range(2) for g in range(2) for t in range(body,length)}
        for row in source.values():
            assert len(row['copy_stages'])==4 and row['expected']==row['consumed']
            report.append(dict(length=length,tensor=row['tensor'],group=row['group'],token=row['token'],
                cache_row_base=row['cache_row_base'],cache_lines_per_copy=ROW//LINE,temp_base=row['temp_base'],
                temp_lines_consumed=len(row['consumed']),copy_stages=' '.join(row['copy_stages']),
                attention_consumer=row['consumer']))
    write_table(a.replay/'attention_tail.csv',report)
    print('verified all 16 body operands and',len(report),'tail rows per four-step run')

if __name__=='__main__':
    main()
