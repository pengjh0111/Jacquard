#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=bench python - <<'PY'
import os
import re
import statistics
import subprocess as sp
from pathlib import Path
from probe.driver import grid,run

def resources(device,rows):
    path="build/bench/probe/p8_dispatch"
    text=sp.check_output(["cuobjdump","-elf",path],text=True)
    shape={}
    symbols={}
    for line in text.splitlines():
        fields=line.split()
        if len(fields)!=7 or fields[3]!="0x2":
            continue
        symbol=fields[-1]
        key=re.search(r"decodeILi(\d+)E",symbol)
        if not key:
            continue
        inst=int(key[1])
        cfg=shape.setdefault(inst,dict(handlers=[0]*64,ffma=[0]*64,brx=0))
        addr,size=int(fields[1],0),int(fields[2],0)
        fn=re.search(r"handlerILi(\d+)ELi(\d+)E",symbol)
        if fn and int(fn[1])==inst:
            symbols[inst,addr]=int(fn[2])
            cfg["handlers"][int(fn[2])]=size
        if "8dispatchILi" in symbol:
            cfg["switch"]=[addr,addr+size]
        if symbol.startswith("_"):
            cfg["kernel"]=size
    inst=None
    with sp.Popen(["cuobjdump","-sass",path],stdout=sp.PIPE,text=True) as proc:
        for line in proc.stdout:
            if "Function :" in line:
                m=re.search(r"decodeILi(\d+)E",line)
                inst=int(m[1]) if m else None
                handler=None
            ins=re.match(r"\s*/\*([a-fA-F0-9]+)\*/",line)
            if inst is None or not ins:
                continue
            addr=int(ins[1],16)
            cfg=shape[inst]
            if (inst,addr) in symbols:
                handler=symbols[inst,addr]
                end=addr+cfg["handlers"][handler]
            if handler is not None and addr<end and "FFMA" in line:
                cfg["ffma"][handler]+=1
            lo,hi=cfg["switch"]
            if lo<=addr<hi and "BRX" in line:
                cfg["brx"]+=1
        if proc.wait():
            raise RuntimeError("cuobjdump failed")
    device["sass_bytes"]=shape
    log=Path(os.environ.get("JQ_PROBE_BUILD_LOG","reports/m2/check.log"))
    lines=log.read_text().splitlines()
    evidence=set()
    for i,s in enumerate(lines):
        if "p8_dispatch_cu" in s:
            if "Function properties" in s:
                evidence.add(s.strip()+" "+lines[i+1].strip())
                if "6decodeI" in s:
                    evidence.add(s.strip()+" "+lines[i+2].strip())
            elif "Potential Performance Loss" in s:
                evidence.add(s.strip())
    device["ptxas"]=sorted(evidence)
    direct={}
    for row in rows:
        if row["status"]!="ok":
            continue
        size=row["instructions"]
        if not row["method"]:
            direct[size,row["fixed"]]=row["cycles_command"]["median"]
        else:
            row["direct"]=statistics.mean(direct[size,i] for i in range(row["k"]))
            row["delta"]=row["cycles_command"]["median"]-row["direct"]
            row["active_bytes"]=sum(shape[size]["handlers"][:row["k"]])

sizes=[0,32,128,512]
cases=grid(instructions=sizes,method=[0],fixed=range(64))
cases+=grid(instructions=sizes,method=[1,2],k=[1,2,4,8,16,32,64],run=[0,1,4,16])
run("p8_dispatch",cases,profile=True,post=resources,cache="warm",commands=1024,
    methods=["direct","switch","pointer"],run_zero="balanced shuffle")
PY
