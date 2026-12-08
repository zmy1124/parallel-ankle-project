"""Generate C++ geometry using only the Python standard library."""
import json,sys
from pathlib import Path
src,dest=map(Path,sys.argv[1:3]);c=json.loads(src.read_text())
rows=[b[k] for b in c['left'] for k in ('A','B0','C0')]
text='#pragma once\n// Generated from config/ankle_geometry.json. Do not edit.\nnamespace ankle_geometry {\n'
text+='constexpr double left[6][3] = {\n'+',\n'.join('  {'+', '.join(map(repr,r))+'}' for r in rows)+'\n};\n'
text+='constexpr double mirror[3] = {'+', '.join(map(repr,c['right_mirror']))+'};\n'
text+='constexpr double direction[4] = {'+', '.join(map(repr,c['motor_directions']['L']+c['motor_directions']['R']))+'};\n}\n'
dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(text)
