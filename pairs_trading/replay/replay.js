"use strict";

const el = id => document.getElementById(id);
const last = sessions.length - 1;
const initial = 10000;
const usd = new Intl.NumberFormat("en-US", {style: "currency", currency: "USD"});
const dateFormat = new Intl.DateTimeFormat("en-GB", {
  day: "numeric", month: "short", year: "numeric", timeZone: "UTC"
});
const dates = sessions.map(row => dateFormat.format(new Date(row.date)));
const date = i => dates[i];
const shortDate = i => date(i).split(" ").slice(0, 2).join(" ");
const signed = n => Math.abs(n) < .005 ? "0.00" : (n > 0 ? "+" : "") + n.toFixed(2);
const money = n => usd.format(n);
const isSignal = i => i >= firstSession && sessions[i].target !== sessions[i-1].target;
const colors = {blue:"#265cdb", amber:"#dc8018", teal:"#008570", red:"#bf4f40", muted:"#637789"};
let day = firstSession;
let period = 60;
let timer = null;
let hover = null;

// Decisions belong to the signal date. Holdings change on the following close.
const trades = [];
for (let i = firstSession; i <= last; i++) {
  if (!isSignal(i)) continue;
  if (sessions[i].target) {
    trades.push({signal: i, open: i+1, direction: sessions[i].target});
  } else {
    trades[trades.length-1].close = i+1;
  }
}

function decision() {
  const today = sessions[day];
  const position = sessions[day-1].target;
  const filled = isSignal(day-1);
  const diff = today.xom - today.expected;
  const relation = Math.abs(diff) < .005 ? "at its estimate" :
    money(Math.abs(diff)) + (diff < 0 ? " below" : " above") + " its estimate";
  let title, reason;
  if (isSignal(day)) {
    if (today.target) {
      title = today.target > 0 ? "Buy XOM · Short CVX" : "Short XOM · Buy CVX";
      reason = "XOM closed " + relation + ". The score is outside the band. Orders execute at the next close.";
    } else {
      title = "Close both positions";
      reason = (day === last-1 ? "The test is ending." : "The score reached the exit level.") +
        " Both positions stay open until the next close.";
    }
  } else if (day === last) {
    title = "Replay complete";
    reason = "The test ends with no open position. Select a date in the trade log to review a decision.";
  } else if (position) {
    title = filled ? "Trade opened" : "Hold both positions";
    reason = (filled ? "The orders filled at today’s close. " : "The trade is still open. ") +
      "The exit signal comes when the score " + (position > 0 ? "rises to −0.2 or higher." : "falls to +0.2 or lower.");
  } else if (filled) {
    title = "Trade closed";
    reason = "Both orders filled at today’s close. The strategy now waits for the next entry signal.";
  } else {
    title = "Wait for a wider gap";
    reason = "XOM closed " + relation + ". The score is between −2 and +2, so no trade is scheduled.";
  }
  el("score").textContent = "Score  " + signed(today.score);
  el("status").textContent = title;
  el("explanation").textContent = reason;
  el("holding").textContent = !position ? "None" :
      position > 0 ? "Long XOM / Short CVX" : "Short XOM / Long CVX";
  el("beta").textContent = today.beta.toFixed(3);
  el("slopeHelp").textContent = "At this close, the updated slope is " + today.beta.toFixed(3) +
    ". With this line held fixed, a 1% rise in CVX corresponds to roughly a " +
    today.beta.toFixed(2) + "% rise in the fitted XOM price.";
}

function portfolio() {
  const multiple = sessions[day].equity;
  const gain = (multiple-1) * initial;
  el("balance").textContent = money(initial * multiple);
  el("profit").textContent = (gain >= 0 ? "Profit " : "Loss ") + money(Math.abs(gain)) + " on $10,000";
  el("return").textContent = signed((multiple-1)*100) + "%";
  el("return").className = gain < 0 ? "negative" : "positive";
  const opened = trades.filter(t => t.open <= day).length;
  el("count").textContent = opened + (opened === 1 ? " trade opened" : " trades opened");
  el("start").textContent = "Since " + date(firstSession);
}

function quotes() {
  const today = sessions[day];
  for (const key of ["xom","cvx"]) {
    const move = (today[key]/sessions[day-1][key]-1)*100;
    el(key).textContent = money(today[key]);
    el(key+"Move").textContent = signed(move) + "%";
    el(key+"Move").className = move < 0 ? "negative" : "positive";
  }
  el("expected").textContent = money(today.expected);
  const difference = today.xom-today.expected;
  el("difference").textContent = "Gap " + (difference > 0 ? "+" : "") + money(difference);
}

function surface(id) {
  const canvas = el(id);
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  const ratio = window.devicePixelRatio || 1;
  const width = Math.round(w*ratio);
  const height = Math.round(h*ratio);
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio,0,0,ratio,0,0);
  ctx.clearRect(0,0,w,h);
  ctx.font = "12px Segoe UI, sans-serif";
  ctx.lineJoin = "round";
  return {ctx,w,h};
}

function line(ctx,points,color,width=1,dash=[]) {
  ctx.beginPath();
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.setLineDash(dash);
  for (const [x,y] of points) ctx.lineTo(x,y);
  ctx.stroke();
  ctx.setLineDash([]);
}

function marker(ctx,x,y,color,r=4) {
  ctx.beginPath();
  ctx.arc(x,y,r,0,2*Math.PI);
  ctx.fillStyle = color;
  ctx.fill();
  ctx.strokeStyle = "white";
  ctx.lineWidth = 1.5;
  ctx.stroke();
}

function miniChart(id,values,color,isEquity=false) {
  const {ctx,w,h} = surface(id);
  if (w < 1 || h < 8) return;
  const low = Math.min(...values);
  const high = Math.max(...values);
  const span = high-low;
  const y = value => span === 0 ? h/2 : 5 + (high-value)/span*(h-10);
  const margin = isEquity && span>0 && h>34 ? 53 : 3;
  const points = values.map((v,i)=>[margin+i*(w-margin-6)/Math.max(1,values.length-1),y(v)]);
  if (isEquity) {
    line(ctx,[[0,y(1)],[w,y(1)]],"#a9bac5",1,[4,4]);
    if (points.length > 1) {
      const fill = ctx.createLinearGradient(0,0,0,h);
      fill.addColorStop(0,color+"35");
      fill.addColorStop(1,color+"02");
      ctx.fillStyle = fill;
      ctx.beginPath();
      ctx.moveTo(3,h);
      for (const [px,py] of points) ctx.lineTo(px,py);
      ctx.lineTo(w-6,h);
      ctx.fill();
    }
  }
  line(ctx,points,color,isEquity?2.2:1.75);
  marker(ctx,...points[points.length-1],color,isEquity?4:3);
  if (isEquity && h>34) {
    ctx.fillStyle = colors.muted;
    ctx.textBaseline = "middle";
    ctx.fillText(span===0 ? "Starting balance" : "$10,000", 1, y(1)<h/2 ? y(1)+12 : y(1)-12);
  }
}

const left = 52;
const right = 12;
const windowStart = () => period ? day-period+1 : 0;

function drawMain(id) {
  const {ctx,w,h} = surface(id);
  const score = id==="scores";
  const start = windowStart();
  const rows = sessions.slice(start,day+1);
  const values = score ? rows.map(v=>v.score) : rows.flatMap(v=>[v.expected,v.xom]);
  const low = Math.min(...values);
  const high = Math.max(...values);
  const bound = Math.max(3,Math.ceil(Math.max(-low,high)*1.05));
  const top = 11;
  const bottom = h-(score ? 24 : 12);
  const min = score ? -bound : low-(high-low)*.08;
  const max = score ? bound : high+(high-low)*.08;
  const x = i => left+(w-left-right)*(i-start)/(day-start);
  const y = v => top+(max-v)/(max-min)*(bottom-top);
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  if (score) {
    ctx.fillStyle = "#fef5e9";
    ctx.fillRect(left,top,w-left-right,y(2)-top);
    ctx.fillRect(left,y(-2),w-left-right,bottom-y(-2));
  }
  const ticks = score ? [2,0,-2] : [0,1,2,3].map(i=>low+i*(high-low)/3);
  for (const tick of ticks) {
    const threshold = score && tick!==0;
    line(ctx,[[left,y(tick)],[w-right,y(tick)]],threshold?"#d79345":"#dee6eb",1,threshold?[5,4]:[]);
    ctx.fillStyle = threshold?"#925820":colors.muted;
    ctx.fillText(score?(tick===2?"+2":String(tick)):"$"+tick.toFixed(1),left-8,y(tick));
  }
  if (start < firstSession && day > firstSession) {
    line(ctx,[[x(firstSession),top],[x(firstSession),bottom]],"#8fa5b5",1,[3,3]);
  }
  function series(key,color,width,dash) {
    const points = rows.map((row,i)=>[x(start+i),y(row[key])]);
    line(ctx,points,color,width,dash);
    marker(ctx,...points[points.length-1],color);
  }
  if (score) {
    series("score","#3a5f76",1.8);
    for (const t of trades) {
      if (t.signal<start || t.signal>day) continue;
      marker(ctx,x(t.signal),y(sessions[t.signal].score),t.direction>0?colors.teal:colors.red,5);
    }
    const divisions = w<460 ? 2 : 4;
    ctx.fillStyle = colors.muted;
    for (let j=0;j<=divisions;j++) {
      const i = Math.round(start+j*(day-start)/divisions);
      ctx.textAlign = j===0?"left":j===divisions?"right":"center";
      const label = day-start>225 ? date(i).split(" ").slice(1).join(" ") : shortDate(i);
      ctx.fillText(label,x(i),h-8);
    }
  } else {
    series("xom",colors.blue,2.4);
    series("expected",colors.amber,2.2,[6,4]);
  }
  if (hover!==null) {
    line(ctx,[[x(hover),top],[x(hover),bottom]],"#61758b",1,[3,2]);
    marker(ctx,x(hover),y(sessions[hover][score?"score":"xom"]),colors.blue);
  }
}

function paint() {
  for (const key of ["xom","cvx","expected"]) {
    const prices = sessions.slice(day-19,day+1).map(v=>v[key]);
    miniChart(key+"Line",prices,key==="expected"?colors.amber:colors.blue);
  }
  const balances = sessions.slice(firstSession,day+1).map(row=>row.equity);
  miniChart("equity",balances,sessions[day].equity>=1?colors.teal:colors.red,true);
  drawMain("price");
  drawMain("scores");
}

function clearHover() {
  hover = null;
  el("tip").hidden = true;
}

function render() {
  clearHover();
  const number = day-firstSession+1;
  const range = el("seek");
  range.value = number-1;
  range.style.background = "linear-gradient(to right,#265cdb "+100*(day-firstSession)/(last-firstSession)+"%,#dfe6ee 0)";
  range.setAttribute("aria-valuetext",date(day));
  el("date").textContent = date(day);
  el("date").dateTime = sessions[day].date;
  el("day").textContent = "Day " + number + " / " + (last-firstSession+1);
  el("chartHint").textContent = windowStart()<firstSession ?
    "Trading starts on "+date(firstSession)+". Earlier dates show training data." :
    "Entry dots: green for buying XOM, red for shorting XOM.";
  el("jump").disabled = nextSignal()===-1;
  el("back").disabled = day===firstSession;
  el("forward").disabled = day===last;
  el("play").classList.toggle("running",timer!==null);
  el("play").querySelector("span").textContent = timer!==null?"Pause":day===last?"Replay":"Play";
  quotes();
  decision();
  portfolio();
  paint();
}

function nextSignal() {
  return sessions.findIndex((_,i)=>i>day && isSignal(i));
}

function stop() {
  clearInterval(timer);
  timer = null;
}

function goTo(index) {
  stop();
  day = Math.min(last,Math.max(firstSession,index));
  render();
}

function start() {
  stop();
  if (day===last) day=firstSession;
  timer = setInterval(()=>{
    day++;
    if (day===last || (el("pauseAt").checked && isSignal(day))) stop();
    render();
  },1000/Number(el("rate").value));
  render();
}

function tradeLog() {
  const filled = trades.filter(trade=>trade.signal<=day);
  const list = el("entries");
  list.replaceChildren();
  if (!filled.length) {
    list.textContent = "No signals yet. Select Next signal to reach the first decision.";
    return;
  }
  const table = document.createElement("table");
  const head = table.createTHead().insertRow();
  for (const title of ["Signal","XOM / CVX","Opened","Closed"]) {
    const th = document.createElement("th");
    th.textContent=title;
    head.append(th);
  }
  const body = table.createTBody();
  for (const trade of filled.reverse()) {
    const row = body.insertRow();
    const link = document.createElement("button");
    link.textContent = date(trade.signal);
    link.onclick = ()=>{
      el("trades").close();
      goTo(trade.signal);
    };
    row.insertCell().append(link);
    row.insertCell().textContent = trade.direction>0?"Buy / Short":"Short / Buy";
    row.insertCell().textContent = trade.open<=day?date(trade.open):"Pending";
    row.insertCell().textContent = trade.close<=day?date(trade.close):"—";
  }
  list.append(table);
}

el("seek").max = last-firstSession;
el("seek").oninput = e=>goTo(firstSession+Number(e.target.value));
el("play").onclick = ()=>timer===null?start():goTo(day);
el("restart").onclick = ()=>goTo(firstSession);
el("back").onclick = ()=>goTo(day-1);
el("forward").onclick = ()=>goTo(day+1);
el("jump").onclick = ()=>goTo(nextSignal());
el("rate").onchange = ()=>{ if (timer!==null) start(); };
document.querySelectorAll("[data-window]").forEach(button=>{
  button.onclick = ()=>{
    period = Number(button.dataset.window);
    document.querySelectorAll("[data-window]").forEach(b=>b.setAttribute("aria-pressed",String(b===button)));
    render();
  };
});

for (const [button,id] of [["guide","help"],["log","trades"]]) {
  const dialog = el(id);
  el(button).onclick = ()=>{
    goTo(day);
    if (id==="trades") tradeLog();
    dialog.showModal();
    dialog.scrollTop=0;
  };
  dialog.querySelector(".close").onclick=()=>dialog.close();
}
for (const id of ["price","scores"]) {
  const canvas = el(id);
  canvas.onpointermove = event=>{
    if (timer!==null || event.pointerType==="touch") return;
    const startDay = windowStart();
    const ratio = (event.offsetX-left)/(canvas.clientWidth-left-right);
    hover = Math.max(startDay,Math.min(day,Math.round(startDay+ratio*(day-startDay))));
    const point = sessions[hover];
    const tip = el("tip");
    tip.innerHTML = "<b>"+date(hover)+"</b><br>XOM "+money(point.xom)+
      "<br>Estimate "+money(point.expected)+"<br>Score "+signed(point.score);
    tip.hidden = false;
    const area = document.querySelector(".charts").getBoundingClientRect();
    const px = event.clientX-area.left;
    tip.style.left = (px>area.width/2?px-tip.offsetWidth-15:px+14)+"px";
    tip.style.top = Math.max(5, Math.min(area.height-tip.offsetHeight-6,event.clientY-area.top-36))+"px";
    drawMain("price");
    drawMain("scores");
  };
  canvas.onpointerleave=()=>{
    clearHover();
    paint();
  };
}
document.addEventListener("keydown",event=>{
  if (document.querySelector("dialog[open]") || event.target.matches("input,select")) return;
  if (event.key==="ArrowLeft" || event.key==="ArrowRight") {
    event.preventDefault();
    goTo(day+(event.key==="ArrowLeft"?-1:1));
  } else if (event.code==="Space" && !event.target.matches("button")) {
    event.preventDefault();
    el("play").click();
  }
});
document.addEventListener("visibilitychange",()=>{ if (document.hidden) goTo(day); });
new ResizeObserver(paint).observe(el("price"));
render();
