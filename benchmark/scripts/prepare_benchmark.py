from pathlib import Path

s = Path("bench_base.cpp").read_text()
s = s.replace('#include "warm.hpp"', '#include "warm_models.hpp"\n#include "row_run.hpp"')
s = s.replace(
    '    if(requested=="mu"||requested=="cold")return warm_run(Q,requested=="mu");',
    '    if(requested=="mu"||requested=="cold")return warm_run(Q,requested=="mu");\n'
    '    if(requested=="row"||requested=="jv")return row_run(Q,requested=="row");'
)
s = s.replace(
    'assert(mode=="plan2"',
    'assert(mode=="row"||mode=="jv"||mode=="plan2"'
)
old_load = '''    if(std::find(modes.begin(),modes.end(),"mu")!=modes.end()){
        assert((tag=="mean"||tag=="memo"||tag=="gust")&&size==256);
        std::ifstream mod("models/"+(tag=="mean"?tag:std::string("memo"))+"-"+city);
        pred23.resize(512);for(auto &v:pred23){mod>>v;assert(mod&&std::isfinite(v));}
    }'''
new_load = '''    if(std::find(modes.begin(),modes.end(),"mu")!=modes.end()){
        ensure_so_loaded(tag, size, K, city);
    }
    if(std::find(modes.begin(),modes.end(),"row")!=modes.end()){
        ensure_row_loaded(tag, size, K, city);
    }'''
assert old_load in s, "old_load not found"
s = s.replace(old_load, new_load)
Path("benchmark.cpp").write_text(s)
print("Generated benchmark.cpp cleanly")
