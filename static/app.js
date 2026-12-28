"use strict";
const byId = id => document.getElementById(id);
const metricNames = {
  boosted_model: "Robust boosted trees", daily_naive: "Previous day",
  weekly_naive: "Previous week", daily_weekly_blend: "Daily / weekly blend"
};
const groupNames = {calendar:"Calendar", weather:"Weather forecast", historical_load:"Historical load"};
const svgNS = "http://www.w3.org/2000/svg";
function fmt(x, n = 2) { return Number(x).toFixed(n); }
function setText(id, value) { byId(id).textContent = value; }
function note(message, error = false) {
  const el = byId("status-message");
  el.textContent = message;
  el.classList.toggle("error", error);
}
async function getJSON(url) {
  const response = await fetch(url, {headers: {"Accept": "application/json"}});
  if (!response.ok) {
    let message = "Request failed (" + response.status + ")";
    try { const error = await response.json(); if (typeof error.detail === "string") message = error.detail; } catch (_) {}
    throw new Error(message);
  }
  return response.json();
}
function element(tag,className,text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
function bars(id, records, max) {
  const host = byId(id);
  host.replaceChildren();
  records.forEach(({label, value, highlight}) => {
    const bar = element("div");
    const header = element("div","bar-label");
    header.append(element("span",null,label),element("strong",null,fmt(value)+" MW"));
    const track = element("div","bar-track");
    const fill = element("div","bar-fill"+(highlight?" highlight":""));
    fill.style.width = Math.max(0,Math.min(100,(value/max)*100))+"%";
    track.append(fill);
    bar.append(header,track);
    host.append(bar);
  });
}
function renderSummary(summary) {
  const m = summary.forecast_metrics_all;
  const interval = summary.intervals, anomaly = summary.anomaly_detection;
  setText("metric-mae",fmt(m.boosted_model.mae_mw)+" MW");
  const gain = summary.relative_mae_improvement_vs_best_naive_pct;
  setText("metric-gain",(gain >= 0 ? "+" : "")+fmt(gain,1)+"%");
  setText("baseline-caption","vs "+metricNames[summary.best_naive_baseline].toLowerCase());
  setText("metric-coverage",fmt(interval.observed_test_coverage*100,1)+"%");
  setText("coverage-caption","Nominal "+fmt(interval.nominal_coverage*100,0)+"% · test observations");
  setText("metric-recall",fmt(anomaly.recall*100,0)+"%");
  setText("anomaly-caption",anomaly.true_positive+" true alerts · "+anomaly.false_positive+" false alerts");
  const recs = Object.entries(m).sort((a,b)=>a[1].mae_mw-b[1].mae_mw)
    .map(([key,value])=>({label:metricNames[key],value:value.mae_mw,highlight:key==="boosted_model"}));
  bars("comparison",recs,Math.max(...recs.map(x=>x.value),.01)*1.12);
  const importance = summary.group_sensitivity.map(v=>({
    label:groupNames[v.group],value:v.mae_increase_mw,highlight:v.mae_increase_mw>0
  }));
  bars("sensitivity",importance,Math.max(...importance.map(x=>x.value),.01)*1.12);
  const timeline = byId("split-timeline");
  timeline.replaceChildren();
  Object.entries(summary.protocol.split).forEach(([key,split])=>{
    const part=element("div","timeline-item");
    part.append(element("b",null,key),element("small",null,
      split.first.slice(0,10)+" → "+split.last.slice(0,10)+" · "+split.hours.toLocaleString()+" h"));
    timeline.append(part);
  });
}
function svgNode(tag, attrs = {}, value) {
  const node = document.createElementNS(svgNS, tag);
  for (const [key,val] of Object.entries(attrs)) node.setAttribute(key,String(val));
  if (value !== undefined) node.textContent = value;
  return node;
}
function chart(day) {
  const svg = byId("forecast-chart"); svg.replaceChildren();
  const rows = day.rows, width=920, height=390, left=62,right=26,top=26,bottom=45;
  const series = rows.flatMap(r=>[r.actual_mw,r.predicted_mw,r.lower_mw,r.upper_mw,r.daily_naive_mw]);
  const min = Math.floor((Math.min(...series)-3)/10)*10, max = Math.ceil((Math.max(...series)+3)/10)*10;
  const px = h => left + (width-left-right)*h/(rows.length-1);
  const py = v => height-bottom-(height-top-bottom)*(v-min)/(max-min);
  const group = svgNode("g",{"font-size":11,"fill":"#a0b5c8","font-family":"system-ui,sans-serif"});
  svg.append(group);
  for(let v=min;v<=max;v+=10){
    group.append(svgNode("line",{x1:left,y1:py(v),x2:width-right,y2:py(v),stroke:"#25384a","stroke-width":1}));
    group.append(svgNode("text",{x:left-12,y:py(v)+4,"text-anchor":"end"},v+""));
  }
  group.append(svgNode("text",{x:8,y:16,"font-size":12,fill:"#c3d3e1"},"MW"));
  for(let h=0;h<24;h+=3) group.append(svgNode("text",{x:px(h),y:height-15,"text-anchor":"middle"},String(h).padStart(2,"0")+":00"));
  group.append(svgNode("text",{x:px(23),y:height-15,"text-anchor":"middle"},"23:00"));
  const point=(r,i,key)=>px(i)+","+py(r[key]);
  const upper=rows.map((r,i)=>point(r,i,"upper_mw")), lower=rows.map((r,i)=>point(r,i,"lower_mw")).reverse();
  svg.append(svgNode("polygon",{points:upper.concat(lower).join(" "),fill:"#51e1bc",opacity:.13,stroke:"#2b8271","stroke-width":1}));
  function line(key,color,thickness,dash){
    svg.append(svgNode("polyline",{points:rows.map((r,i)=>point(r,i,key)).join(" "),fill:"none",stroke:color,
      "stroke-width":thickness,"stroke-linejoin":"round","stroke-linecap":"round",...(dash?{"stroke-dasharray":dash}:{})}));
  }
  line("daily_naive_mw","#75b5ff",1.6,"6 5"); line("predicted_mw","#51e1bc",3); line("actual_mw","#ffd17a",2.6);
  rows.forEach((r,i)=>{
    const marker=svgNode("circle",{cx:px(i),cy:py(r.actual_mw),r:r.anomaly_alert?6:2.3,fill:r.anomaly_alert?"#ff8790":"#ffd17a",
      stroke:r.anomaly_alert?"#ffe0e3":"#ffd17a","stroke-width":r.anomaly_alert?1.5:0});
    marker.append(svgNode("title",{},r.timestamp.slice(11,16)+" UTC · observed "+fmt(r.actual_mw)+" MW · forecast "+fmt(r.predicted_mw)+" MW"+(r.anomaly_alert?" · ALERT":"")));
    svg.append(marker);
  });
}
function renderDay(day) {
  setText("issue-time","Issued "+day.issue_time.slice(0,16).replace("T"," ")+" UTC");
  setText("day-badge",fmt(day.model_metrics.mae_mw)+" MW daily MAE");
  setText("audit-summary",day.alert_count+" residual alert"+(day.alert_count===1?"":"s")+" · "+day.target_date);
  chart(day);
  const table = byId("audit-table");
  table.replaceChildren();
  day.rows.forEach(row=>{
    const tr=element("tr",row.anomaly_alert?"flagged":null);
    const vals=[
      row.timestamp.slice(11,16),fmt(row.actual_mw),fmt(row.predicted_mw),
      fmt(row.lower_mw,1)+" – "+fmt(row.upper_mw,1),fmt(row.absolute_residual_mw),
      row.anomaly_alert?"ALERT":"—",row.anomaly_truth?"INJECTED":"—"
    ];
    vals.forEach((v,i)=>tr.append(element("td",i===5&&row.anomaly_alert?"alert-yes":i===6&&row.anomaly_truth?"truth-yes":null,v)));
    table.append(tr);
  });
}
let requestVersion=0;
async function fetchDay(date){
  const version=++requestVersion;
  note("Retrieving synthetic holdout day…");
  try{
    const day=await getJSON("/api/forecast?date="+encodeURIComponent(date));
    if(version!==requestVersion)return;
    renderDay(day); note("");
  }catch(error){ if(version===requestVersion)note(error.message,true); }
}
async function start(){
  const select=byId("target-date");
  try{
    const summary=await getJSON("/api/summary");
    renderSummary(summary);
    const choices=await getJSON("/api/dates");
    select.replaceChildren();
    choices.dates.forEach(date=>{const option=element("option",null,date);option.value=date;select.append(option);});
    select.value=choices.default_date;
    select.disabled=false;
    select.addEventListener("change",()=>fetchDay(select.value));
    await fetchDay(select.value);
  }catch(error){
    note("Unable to initialize the demo: "+error.message+". Check the local server and reload.",true);
  }
}
start();
