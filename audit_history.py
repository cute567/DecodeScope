"""Verify compact histories supplied to each native materialization copy."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import onnx
from replay import LINE, ROW, PACKET, write_table


def main(cap, out):
    m=json.loads((cap/'manifest.json').read_text())
    assert m['mode']=='matched'
    packets=np.memmap(out/'dma.bin',dtype=PACKET,mode='r')
    rows=list(csv.DictReader((out/'kernels.csv').open()))
    offsets=packets['stage'].searchsorted(np.arange(len(rows)+1))
    report=[]
    index=0
    for step in m['steps']:
        n=step['pos']
        copied=[set(),set()]
        counts=[0,0]
        for key in step['kernels']:
            seg=packets[offsets[index]:offsets[index+1]]
            index+=1
            g=onnx.load(cap/key/'tile_graph.onnx').graph
            if g.name!='copy':
                continue
            attrs=json.loads((cap/key/'attribute.json').read_text())['address_info']
            for j,b in enumerate(step['input_bases']):
                src=attrs['arg0']
                if not b<=src<b+2*n*ROW:
                    continue
                group,off=divmod(src-b,n*ROW)
                dst=step['output_bases'][j]+group*(n+1)*ROW+off
                assert dst==attrs['arg2']
                read=seg['addr'][seg['op']==0].astype('int64')
                wrote=seg['addr'][seg['op']==5].astype('int64')
                assert set(read-src)==set(wrote-dst)
                assert len(read)==len(wrote) and len(read)>0
                assert np.all((read>=b+group*n*ROW)&(read<b+(group+1)*n*ROW))
                counts[j]+=len(read)
                copied[j].update(read.tolist())
        for j,b in enumerate(step['input_bases']):
            assert copied[j]==set(range(b,b+2*n*ROW,LINE)) and counts[j]==2*n*ROW//LINE
            report.append(dict(length=n+1,history_length=n,tensor=('K','V')[j],base=b,
                               history_read_bytes=counts[j]*LINE,matched_copy=True))
    write_table(out/'history.csv',report)

if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
