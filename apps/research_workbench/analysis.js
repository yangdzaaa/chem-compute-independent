"use strict";
const $ = id => document.getElementById(id);
const labels = {
  import:"导入完整结果",from_task:"复用已有任务分析",tables:"科学量与张量表",orbitals:"轨道与能隙",trajectory:"轨迹与反应坐标",
  uv_vis:"UV-Vis 光谱",raman:"Raman 光谱",vibration:"生成振动动画场景",scene:"生成分子场景",
  load:"读取共享文档",save:"保存共享文档",revisions:"文件历史",restore:"恢复文件版本",
  render:"导出场景图片",plot_export:"导出科学图",animation:"导出动画 GIF",sequence:"导出逐帧图片",field:"读取 CUBE 场",profile:"一维剖面",
  slice:"二维切片与等高线",slice_export:"导出切片图",combine:"格点运算",integrate:"积分与电荷位移",isosurface:"等值面",
  wavefunction:"波函数信息",multiwfn:"Multiwfn 高级分析",export_data:"导出科学数据",capabilities:"可用分析能力"
};
const examples = {
  uv_vis:{fwhm:.2,axis:"eV",peak_shape:"gaussian",samples:1001},
  raman:{fwhm:16,laser_wavelength_nm:532,temperature_k:298.15,activity_convention:"static"},
  vibration:{mode_index:0,amplitude_angstrom:.3,frame_count:24},trajectory:{coordinate:[0,1]},
  profile:{start:[0,0,0],end:[1,1,1],samples:101},
  slice:{origin:[0,0,0],u:[2,0,0],v:[0,2,0],shape:[100,100],contours:[.01,.02]},
  integrate:{axis:2},isosurface:{level:.02},combine:{coefficients:[1,-1]},animation:{duration_ms:80,dpi:72}
};
let revision = null;
for (const [value,label] of Object.entries(labels)) $("operation").add(new Option(label,value));
function chooseOperation(){
  $("parameters").value = JSON.stringify(examples[$("operation").value] || {},null,2);
  $("hint").textContent = "路径相对于当前项目。原子、振动模式和结构帧编号从 0 开始；图形和场景保存后可以继续编辑。";
}
$("operation").addEventListener("change",chooseOperation);
function requestBody(){
  const body = {...JSON.parse($("options").value || "{}"),operation:$("operation").value,
    engine:$("engine").value,parameters:JSON.parse($("parameters").value || "{}")};
  for (const [id,key] of [["source","source_path"],["path","path"],["output","output_path"],["stem","output_stem"]])
    if ($(id).value.trim()) body[key] = $(id).value.trim();
  if (["field","profile","slice","integrate","isosurface","combine"].includes(body.operation))
    body.field_path = body.source_path;
  return body;
}
async function execute(body){
  $("run").disabled=true;$("save").disabled=true;$("status").textContent="处理中…";
  try{
    const project=$("project").value;
    const response=await fetch(`/api/projects/${encodeURIComponent(project)}/analysis`,{
      method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
    const result=await response.json();
    if(!response.ok || result.status==="blocked") throw new Error(JSON.stringify(result));
    $("result").textContent=JSON.stringify(result,null,2);
    if(result.document){$("document").value=JSON.stringify(result.document,null,2);revision=result.sha256 || null;}
    else if(result.sha256 && body.operation==="save") revision=result.sha256;
    $("artifacts").replaceChildren();
    const artifacts=result.artifacts || result.result?.artifacts || (result.result?.path ? [result.result] : []);
    for(const artifact of artifacts){
      const url=`/api/projects/${encodeURIComponent(project)}/contents/${artifact.path.split("/").map(encodeURIComponent).join("/")}?download=1`;
      const link=document.createElement("a");link.href=url;link.textContent=artifact.path;link.download="";$("artifacts").append(link);
      if(/\.(png|gif)$/i.test(artifact.path)){const img=document.createElement("img");img.src=url;img.alt=artifact.path;$("artifacts").append(img);}
    }
    $("status").textContent="已完成";
  }catch(error){$("status").textContent="操作未完成";$("result").textContent=String(error);}
  finally{$("run").disabled=false;$("save").disabled=false;}
}
$("analysis-form").addEventListener("submit",event=>{event.preventDefault();try{void execute(requestBody());}catch(error){$("status").textContent=String(error);}});
$("save").addEventListener("click",()=>{try{void execute({operation:"save",path:$("path").value,
  document:JSON.parse($("document").value),base_sha256:revision});}catch(error){$("status").textContent=String(error);}});
void fetch("/api/projects").then(r=>r.json()).then(catalog=>{
  for(const project of catalog.projects || []) $("project").add(new Option(project.name,project.id));
  const selected=new URLSearchParams(location.search).get("project");if(selected)$("project").value=selected;
  chooseOperation();
}).catch(error=>{$("status").textContent="无法读取项目："+String(error);});
