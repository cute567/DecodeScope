"""Run four captured decoder steps in order. Audit global 32 B DMA lines at injection."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import onnx

LINE = 32
ROW = 128 * 4
PACKET = [('addr', '<u8'), ('stage', '<u4'), ('op', '<u4')]


def write_table(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def measure(args, keys, cap, out):
    packet_file = out / 'dma.bin'
    manifest = out / 'graphs.tsv'
    rows = []
    for key in keys:
        attributes = cap / key / 'attribute.json'
        if args.overrides and (args.overrides / f'{key}.json').is_file():
            attributes = args.overrides / f'{key}.json'
        rows.append(f"{cap/key/'tile_graph.onnx'}\t{attributes}\n")
    manifest.write_text(''.join(rows))
    if not args.audit_only:
        env = {k:v for k,v in os.environ.items() if not k.startswith('GQA_')}
        env.update(GQA_KV_LINES='0', APPEND_DMA_FILE=str(packet_file))
        with (out/'sim.log').open('w') as log:
            subprocess.run([args.binary.resolve(), args.config.resolve(), manifest], env=env,
                           check=True, stdout=log, stderr=subprocess.STDOUT)
    cycles = []
    end = 0
    for line in (out/'sim.log').open():
        if line.startswith('STAGE_END,'):
            _, idx, final, elapsed = line.strip().split(',')
            assert int(idx) == len(cycles)
            cycles.append(int(elapsed))
            end += int(elapsed)
            assert end == int(final)
    assert len(cycles) == len(keys)
    packets = np.memmap(packet_file, mode='r', dtype=PACKET)
    assert packets['stage'].min() == 0 and packets['stage'].max() == len(keys)-1
    assert np.all(packets['stage'][1:] >= packets['stage'][:-1])
    return cycles, packets, packets['stage'].searchsorted(np.arange(len(keys)+1))


def audit(step, mode, capacity, init, segments):
    length = step['pos'] + 1
    bases = step['output_bases']
    span = capacity if mode in ('slots', 'append') else length
    group_bytes = span * ROW
    assert abs(bases[1] - bases[0]) >= 2*group_bytes
    assert all(b % LINE == 0 for b in bases)
    sets = [[set(),set()] for _ in bases]  # [K/V][read/write], relative byte addresses
    wrong_group = 0
    extra_reads = extra_writes = unrelated_writes = 0
    stages = []
    for key, graph, attrs, cycles, seg in segments:
        counts = [0, 0]
        roles = set()
        for name, arg in attrs.items():
            for j,b in enumerate(bases):
                belongs = b <= arg < b+2*group_bytes
                for write in (0, 1):
                    if not belongs and not (write and mode=='slots'):
                        continue
                    addr = seg['addr'][seg['op'] == 2*int(name[3:])+write]
                    if not belongs:
                        unrelated_writes += int(((addr >= b) & (addr < b+2*group_bytes)).sum())
                        continue
                    if not len(addr):
                        continue
                    relative = addr.astype('int64')-b
                    assert np.all(relative % LINE == 0)
                    sets[j][write].update(np.unique(relative).tolist())
                    counts[write] += len(addr)*LINE
                    group = relative//group_bytes
                    token = relative%group_bytes//ROW
                    if mode in ('slots','matched'):
                        wrong_group += int((group != (arg-b)//group_bytes).sum())
                    bad = (group < 0) | (group >= 2)
                    if not write:
                        roles.add(('QK','AV')[j])
                        extra_reads += int((bad | (token >= length)).sum())
                    else:
                        allowed_token = token == length-1 if mode in ('slots','append') and not init else True
                        extra_writes += int((bad | ~np.asarray(allowed_token)).sum())
        nwrite = int(np.count_nonzero(seg['op'] & 1))
        stages.append(dict(total_dma_read_bytes=(len(seg)-nwrite)*LINE,total_dma_write_bytes=nwrite*LINE,kernel=key,name=graph,length=length,cycles=cycles,cache_reads=counts[0],
                           cache_writes=counts[1],read_role='+'.join(sorted(roles))))
    groups = []
    missing = [[0,0],[0,0]]
    passed = True
    expected_write_bytes = 0
    for j,b in enumerate(bases):
        target = [set(), set()]
        for g in (0,1):
            start = g*group_bytes
            read = set() if init else set(range(start,start+length*ROW,LINE))
            if init:
                write = set(range(start,start+group_bytes,LINE))
            elif mode in ('slots','append'):
                write = set(range(start+(length-1)*ROW,start+length*ROW,LINE))
            else:
                write = read
            for direction,expected in enumerate((read,write)):
                target[direction].update(expected)
                missing[j][direction] += len(expected-sets[j][direction])
            expected_write_bytes += len(write)*LINE
            groups.append(dict(length=length,tensor=('K','V')[j],group=g,group_base=b+start,
                               group_stride_bytes=group_bytes,prefix_last_line=b+start+length*ROW-LINE,
                               append_address='' if init else b+start+(length-1)*ROW,
                               read_expected=len(read),read_missing=len(read-sets[j][0]),
                               write_expected=len(write),write_missing=len(write-sets[j][1])))
        passed &= target == sets[j]
    writes = sum(s['cache_writes'] for s in stages)
    errors = step.get('errors', ['']*3)
    result = dict(mode=mode,length=length,capacity=span,k_base=bases[0],v_base=bases[1],
                  kernels=len(stages),cycles=sum(s['cycles'] for s in stages),
                  total_dma_read_bytes=sum(s['total_dma_read_bytes'] for s in stages),
                  total_dma_write_bytes=sum(s['total_dma_write_bytes'] for s in stages),
                  write_bytes=writes,read_bytes=sum(s['cache_reads'] for s in stages),
                  K_read_missing=missing[0][0],V_read_missing=missing[1][0],
                  K_write_missing=missing[0][1],V_write_missing=missing[1][1],
                  unexpected_read_packets=extra_reads,unexpected_write_packets=extra_writes,
                  operand_wrong_group_packets=wrong_group,other_operand_writes_into_cache=unrelated_writes,
                  dma_contract_pass=bool(passed and expected_write_bytes==writes and not wrong_group and not unrelated_writes),
                  max_output_error=errors[0],max_K_error=errors[1],max_V_error=errors[2])
    return result, stages, groups


def main():
    p = argparse.ArgumentParser()
    for key in ('capture','binary','config','out'):
        p.add_argument(key,type=Path)
    p.add_argument('--phase',choices=('decode','initialization'),default='decode')
    p.add_argument('--audit-only',action='store_true')
    p.add_argument('--overrides', type=Path)
    args = p.parse_args()
    cap = args.capture.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    m = json.loads((cap/'manifest.json').read_text())
    init = args.phase == 'initialization'
    if init:
        assert m['initialization']['validated']
        steps = [dict(m['initialization'],pos=m['length']-2,output_bases=m['steps'][0]['input_bases'])]
    else:
        steps = m['steps']
        assert len(steps)==4 and all(len(s['errors'])==3 for s in steps)
        for i,s in enumerate(steps):
            assert s['pos']==m['length']-1+i
            if i:
                assert steps[i-1]['output_bases']==s['input_bases']
            if m['mode']=='slots':
                assert s['input_bases']==s['output_bases']
    keys = [k for s in steps for k in s['kernels']]
    cycles, packets, offsets = measure(args,keys,cap,out)
    def segments():
        for i,key in enumerate(keys):
            g = onnx.load(cap/key/'tile_graph.onnx').graph
            attrs = json.loads((cap/key/'attribute.json').read_text())['address_info']
            yield key,g.name,attrs,cycles[i],packets[offsets[i]:offsets[i+1]]
    import itertools
    it = segments()
    summary, stages, groups = [], [], []
    for step in steps:
        row, ks, gs = audit(step,m['mode'],m['capacity'],init,itertools.islice(it,len(step['kernels'])))
        summary.append(row)
        stages.extend(ks)
        groups.extend(gs)
    for name,rows in [('steps',summary),('kernels',stages),('groups',groups)]:
        write_table(out/(name+'.csv'),rows)
    print('completed',[(r['length'],r['cycles'],r['write_bytes'],r['dma_contract_pass']) for r in summary])

if __name__ == '__main__':
    main()
