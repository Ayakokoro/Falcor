import re,subprocess,pathlib,concurrent.futures,sys
from experiment import repo, work, variant, flags_for
n=variant(sys.argv[1])
build=repo/"build/windows-ninja-msvc"
obj=work/str(n)/"plugin"
obj.mkdir(parents=True,exist_ok=True)
commands=subprocess.check_output([str(repo/"tools/.packman/ninja/ninja.exe"),"-f","build-Release.ninja","-t","commands","Voxelization"],cwd=build,text=True).splitlines()
def compile_one(line):
    name=pathlib.Path(line.split(" -c ")[-1]).name
    assert name.endswith(".cpp")
    line=re.sub(r'/Fo\S+',lambda m:"/Fo"+str(obj/(name+".obj")),line)
    line=re.sub(r'/Fd\S+',lambda m:"/Fd"+str(obj/(name+".pdb")),line)
    line=line.replace("/showIncludes","").replace(" -c "," "+" ".join(flags_for(n))+" -c ")
    print("Compiling",name,flush=True)
    subprocess.run(line,cwd=build,check=True)
with concurrent.futures.ThreadPoolExecutor(5) as pool:
    list(pool.map(compile_one,commands[-6:-1]))
link=commands[-1].split(" -- ")[1].split("  &&")[0]
assert "link.exe /nologo" in link
link=re.sub(r'\S+\\([^\\ ]+\.cpp\.obj)',lambda m:str(obj/m[1]),link)
for flag,ext in (("out","dll"),("implib","lib"),("pdb","pdb")):
    link=re.sub("/"+flag+r":\S+",lambda m:"/"+flag+":"+str(obj/("Voxelization."+ext)),link)
subprocess.run(link,cwd=build,check=True)
