// --- Configuration ---
const ROWS = 4, COLS = 4; // grid size
const ACTIONS = ['up','right','down','left'];

// environment: start at (0,0), goal at (3,3). Walls none for simplicity.
const START = {r:0,c:0};
const GOAL = {r:ROWS-1,c:COLS-1};

// DOM
const canvas = document.getElementById('gridCanvas');
const ctx = canvas.getContext('2d');
const rewardGraphCanvas = document.getElementById('rewardGraph');
const rewardCtx = rewardGraphCanvas.getContext('2d');
const qTableBody = document.getElementById('qTableBody');
const episodeEl = document.getElementById('episode');
const stepEl = document.getElementById('step');
const avgRewardEl = document.getElementById('avgReward');

const alphaSlider = document.getElementById('alpha');
const gammaSlider = document.getElementById('gamma');
const epsilonSlider = document.getElementById('epsilon');
const speedSlider = document.getElementById('speed');
const alphaVal = document.getElementById('alphaVal');
const gammaVal = document.getElementById('gammaVal');
const epsilonVal = document.getElementById('epsilonVal');
const speedVal = document.getElementById('speedVal');

const startBtn = document.getElementById('startBtn');
const pauseBtn = document.getElementById('pauseBtn');
const resetBtn = document.getElementById('resetBtn');
const oneStepBtn = document.getElementById('oneStepBtn');

const policyRandom = document.getElementById('policyRandom');
const policyEps = document.getElementById('policyEps');
const policyGreedy = document.getElementById('policyGreedy');
const fastTrainBtn = document.getElementById('fastTrainBtn');

// rewards
const GOAL_REWARD = 1;
const STEP_REWARD = 0;
const WALL_REWARD = -1;
document.getElementById('goalR').innerText = GOAL_REWARD>0?`+${GOAL_REWARD}`:GOAL_REWARD;
document.getElementById('stepR').innerText = STEP_REWARD;
document.getElementById('wallR').innerText = WALL_REWARD;

// --- Q-table and state ---
let Q = null; // 3D array Q[r][c][a]
let agent = {r:START.r,c:START.c};

function makeQ(){
  const q = new Array(ROWS);
  for(let r=0;r<ROWS;r++){
    q[r] = new Array(COLS);
    for(let c=0;c<COLS;c++){
      q[r][c] = new Array(ACTIONS.length).fill(0);
    }
  }
  return q;
}

// initialize
let episode = 0, step = 0;
let running = false;
let intervalId = null;

// reward tracking
let episodeRewards = [];
let currentEpisodeReward = 0;

function reset(){
  Q = makeQ();
  agent = {r:START.r,c:START.c};
  episode = 0; step = 0; running = false;
  episodeRewards = [];
  currentEpisodeReward = 0;
  document.querySelector('.stats-grid').classList.remove('running');
  clearInterval(intervalId);
  intervalId = null;
  updateUI(); draw(); drawRewardGraph();
}

// helper: state validity and transition
function inGrid(r,c){return r>=0 && r<ROWS && c>=0 && c<COLS}
function stepEnv(state, actionIdx){
  const act = ACTIONS[actionIdx];
  const nr = state.r + (act==='up'?-1:act==='down'?1:0);
  const nc = state.c + (act==='left'?-1:act==='right'?1:0);
  if(!inGrid(nr,nc)){
    // bumped wall -> stay in place
    return {next:{r:state.r,c:state.c}, reward:WALL_REWARD, done:false};
  }
  const next = {r:nr,c:nc};
  const done = (next.r===GOAL.r && next.c===GOAL.c);
  return {next, reward: done?GOAL_REWARD:STEP_REWARD, done};
}

// choose action using epsilon-greedy
function chooseAction(s, epsilon){
  if(Math.random() < epsilon) return Math.floor(Math.random()*ACTIONS.length);
  // otherwise greedy
  const vals = Q[s.r][s.c];
  let best=0; for(let i=1;i<vals.length;i++) if(vals[i]>vals[best]) best=i;
  return best;
}

// perform one Q-learning update step (single action + update)
function qStep(){
  const alpha = parseFloat(alphaSlider.value);
  const gamma = parseFloat(gammaSlider.value);
  const epsilon = parseFloat(epsilonSlider.value);

  // choose action
  const a = chooseAction(agent, epsilon);
  const {next, reward, done} = stepEnv(agent, a);

  // target
  const nextVals = Q[next.r][next.c];
  const maxNext = Math.max(...nextVals);
  const y = reward + (done?0: gamma * maxNext);

  // TD update
  const cur = Q[agent.r][agent.c][a];
  Q[agent.r][agent.c][a] = cur + alpha * (y - cur);

  // move agent
  agent = {r: next.r, c: next.c};

  // track rewards
  currentEpisodeReward += reward;

  step++;
  if(done){
    episode++;
    episodeRewards.push(currentEpisodeReward);
    currentEpisodeReward = 0;
    agent = {r:START.r,c:START.c};
    step = 0;
    drawRewardGraph();
  }

  updateUI(); draw();
}

// draw grid + agent + Q arrows and values
function draw(){
  ctx.clearRect(0,0,canvas.width,canvas.height);
  const pad = 40;
  const w = canvas.width - pad*2;
  const h = canvas.height - pad*2;
  const cellW = Math.floor(w / COLS);
  const cellH = Math.floor(h / ROWS);
  const size = Math.min(cellW, cellH);

  // background gradient
  const bgGrad = ctx.createRadialGradient(canvas.width/2, canvas.height/2, 0, canvas.width/2, canvas.height/2, canvas.width/2);
  bgGrad.addColorStop(0, '#0f1a2e');
  bgGrad.addColorStop(1, '#0a1220');
  ctx.fillStyle = bgGrad;
  ctx.fillRect(0,0,canvas.width,canvas.height);

  // add subtle background pattern
  ctx.strokeStyle = 'rgba(99,179,237,0.03)';
  ctx.lineWidth = 1;
  for(let i = 0; i <= COLS; i++){
    const x = pad + i*size;
    ctx.beginPath();
    ctx.moveTo(x, pad);
    ctx.lineTo(x, pad + ROWS*size);
    ctx.stroke();
  }
  for(let i = 0; i <= ROWS; i++){
    const y = pad + i*size;
    ctx.beginPath();
    ctx.moveTo(pad, y);
    ctx.lineTo(pad + COLS*size, y);
    ctx.stroke();
  }

  // add corner dots at intersections for aesthetic
  ctx.fillStyle = 'rgba(0,212,255,0.2)';
  for(let i = 0; i <= COLS; i++){
    for(let j = 0; j <= ROWS; j++){
      const x = pad + i*size;
      const y = pad + j*size;
      ctx.beginPath();
      ctx.arc(x, y, 2, 0, Math.PI*2);
      ctx.fill();
    }
  }

  // add row and column labels
  ctx.fillStyle = 'rgba(99,179,237,0.5)';
  ctx.font = '11px monospace';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';

  // column labels (top)
  for(let c = 0; c < COLS; c++){
    const x = pad + c*size + size/2;
    ctx.fillText(c, x, pad - 15);
  }

  // row labels (left)
  ctx.textAlign = 'right';
  for(let r = 0; r < ROWS; r++){
    const y = pad + r*size + size/2;
    ctx.fillText(r, pad - 15, y);
  }

  // grid
  for(let r=0;r<ROWS;r++){
    for(let c=0;c<COLS;c++){
      const x = pad + c*size;
      const y = pad + r*size;

      // cell bg with depth
      if(r===GOAL.r && c===GOAL.c){
        // goal cell with glow and depth
        const goalGrad = ctx.createRadialGradient(x+size/2, y+size/2, 0, x+size/2, y+size/2, size/2);
        goalGrad.addColorStop(0, 'rgba(16,185,129,0.35)');
        goalGrad.addColorStop(0.6, 'rgba(16,185,129,0.15)');
        goalGrad.addColorStop(1, 'rgba(16,185,129,0.05)');
        ctx.fillStyle = goalGrad;
        ctx.fillRect(x+4,y+4,size-8,size-8);

        // goal border glow
        ctx.shadowBlur = 15;
        ctx.shadowColor = 'rgba(16,185,129,0.6)';
        ctx.strokeStyle = 'rgba(16,185,129,0.8)';
        ctx.lineWidth = 2;
        ctx.strokeRect(x+4,y+4,size-8,size-8);
        ctx.shadowBlur = 0;

        // goal icon
        ctx.fillStyle = 'rgba(16,185,129,0.9)';
        ctx.font = 'bold 28px sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText('🎯', x+size/2, y+size/2);
      } else if(r===START.r && c===START.c && !(agent.r===START.r && agent.c===START.c)){
        // start cell with gradient
        const startGrad = ctx.createRadialGradient(x+size/2, y+size/2, 0, x+size/2, y+size/2, size/2);
        startGrad.addColorStop(0, 'rgba(99,179,237,0.15)');
        startGrad.addColorStop(1, 'rgba(99,179,237,0.03)');
        ctx.fillStyle = startGrad;
        ctx.fillRect(x+4,y+4,size-8,size-8);

        // start border
        ctx.strokeStyle = 'rgba(99,179,237,0.3)';
        ctx.lineWidth = 1.5;
        ctx.strokeRect(x+4,y+4,size-8,size-8);
      } else {
        // regular cell with subtle gradient
        const cellGrad = ctx.createLinearGradient(x, y, x+size, y+size);
        cellGrad.addColorStop(0, 'rgba(255,255,255,0.04)');
        cellGrad.addColorStop(1, 'rgba(255,255,255,0.01)');
        ctx.fillStyle = cellGrad;
        ctx.fillRect(x+4,y+4,size-8,size-8);

        // inner shadow for depth
        ctx.strokeStyle = 'rgba(0,0,0,0.3)';
        ctx.lineWidth = 1;
        ctx.strokeRect(x+4,y+4,size-8,size-8);
      }

      // outer cell border
      ctx.strokeStyle = 'rgba(99,179,237,0.2)';
      ctx.lineWidth = 2;
      ctx.strokeRect(x+2,y+2,size-4,size-4);

      // draw Q-values as small arrows + numbers inside the cell
      const vals = Q[r][c];
      const cx = x + (size/2);
      const cy = y + (size/2);

      // compute a simple normalization for arrow sizes
      const m = Math.max(...vals.map(v=>Math.abs(v))) || 1;

      // up
      drawArrow(cx, cy - size*0.28, 0, -1, vals[0]/m, size*0.2);
      // right
      drawArrow(cx + size*0.28, cy, 1, 0, vals[1]/m, size*0.2);
      // down
      drawArrow(cx, cy + size*0.28, 0, 1, vals[2]/m, size*0.2);
      // left
      drawArrow(cx - size*0.28, cy, -1, 0, vals[3]/m, size*0.2);

      // draw numeric best value
      const best = vals.indexOf(Math.max(...vals));
      const bestVal = vals[best].toFixed(2);

      // number with shadow for visibility
      ctx.shadowColor = 'rgba(0,0,0,0.8)';
      ctx.shadowBlur = 4;
      ctx.fillStyle = '#00d4ff';
      ctx.font = 'bold 12px monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(bestVal, cx, y + size - 15);
      ctx.shadowBlur = 0;
    }
  }

  // draw agent with enhanced glow effect
  const ax = pad + agent.c*size + size/2;
  const ay = pad + agent.r*size + size/2;
  const agentRadius = Math.min(size*0.28, 26);

  // outer glow ring
  ctx.shadowBlur = 25;
  ctx.shadowColor = 'rgba(0,212,255,0.8)';
  ctx.beginPath();
  ctx.arc(ax, ay, agentRadius, 0, Math.PI*2);
  const outerGrad = ctx.createRadialGradient(ax, ay, 0, ax, ay, agentRadius);
  outerGrad.addColorStop(0, 'rgba(0,212,255,0.3)');
  outerGrad.addColorStop(0.7, 'rgba(0,212,255,0.1)');
  outerGrad.addColorStop(1, 'rgba(0,212,255,0)');
  ctx.fillStyle = outerGrad;
  ctx.fill();

  // reset shadow
  ctx.shadowBlur = 0;

  // main circle with gradient
  ctx.beginPath();
  ctx.arc(ax, ay, agentRadius * 0.7, 0, Math.PI*2);
  const agentGrad = ctx.createRadialGradient(ax - 3, ay - 3, 0, ax, ay, agentRadius * 0.7);
  agentGrad.addColorStop(0, '#4df0ff');
  agentGrad.addColorStop(0.5, '#00d4ff');
  agentGrad.addColorStop(1, '#0096c7');
  ctx.fillStyle = agentGrad;
  ctx.fill();

  // border for agent
  ctx.strokeStyle = '#00d4ff';
  ctx.lineWidth = 2;
  ctx.stroke();

  // inner circle for depth
  ctx.beginPath();
  ctx.arc(ax, ay, agentRadius * 0.45, 0, Math.PI*2);
  ctx.fillStyle = 'rgba(0,31,63,0.8)';
  ctx.fill();

  // agent label with shadow
  ctx.shadowColor = 'rgba(0,212,255,0.8)';
  ctx.shadowBlur = 4;
  ctx.fillStyle = '#00d4ff';
  ctx.font = 'bold 16px sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText('A', ax, ay);
  ctx.shadowBlur = 0;
}

function drawArrow(x,y,dx,dy,score,fsize){
  // dx,dy unit direction; score in [-1,1] indicates strength
  const len = Math.max(10, Math.min(28, Math.abs(score)*fsize*1.8));
  const sx = x - dx*len*0.4;
  const sy = y - dy*len*0.4;
  const ex = x + dx*len*0.6;
  const ey = y + dy*len*0.6;

  // color scaled by sign and intensity
  const val = Math.max(Math.min(score,1),-1);
  const absVal = Math.abs(val);
  let color, glowColor;

  if(val>=0){
    // positive Q-values: cyan gradient
    const alpha = 0.5 + 0.5*val;
    color = `rgba(0,212,255,${alpha})`;
    glowColor = `rgba(0,212,255,${alpha * 0.5})`;
  } else {
    // negative Q-values: red gradient
    const alpha = 0.4 + 0.6*(-val);
    color = `rgba(239,68,68,${alpha})`;
    glowColor = `rgba(239,68,68,${alpha * 0.5})`;
  }

  // draw line with glow
  const lineWidth = Math.max(2.5, absVal*4);

  // outer glow
  ctx.beginPath();
  ctx.strokeStyle = glowColor;
  ctx.lineWidth = lineWidth + 2;
  ctx.moveTo(sx,sy);
  ctx.lineTo(ex,ey);
  ctx.stroke();

  // main line
  ctx.beginPath();
  ctx.strokeStyle = color;
  ctx.lineWidth = lineWidth;
  ctx.moveTo(sx,sy);
  ctx.lineTo(ex,ey);
  ctx.stroke();

  // arrow head
  const headSize = 6 + absVal*4;

  // head glow
  ctx.beginPath();
  ctx.moveTo(ex,ey);
  ctx.lineTo(ex - dy*headSize*0.7 - dx*headSize, ey + dx*headSize*0.7 - dy*headSize);
  ctx.lineTo(ex + dy*headSize*0.7 - dx*headSize, ey - dx*headSize*0.7 - dy*headSize);
  ctx.closePath();
  ctx.fillStyle = glowColor;
  ctx.fill();

  // main head
  ctx.beginPath();
  ctx.moveTo(ex,ey);
  ctx.lineTo(ex - dy*(headSize-1)*0.7 - dx*(headSize-1), ey + dx*(headSize-1)*0.7 - dy*(headSize-1));
  ctx.lineTo(ex + dy*(headSize-1)*0.7 - dx*(headSize-1), ey - dx*(headSize-1)*0.7 - dy*(headSize-1));
  ctx.closePath();
  ctx.fillStyle = color;
  ctx.fill();
}

// draw reward graph
function drawRewardGraph(){
  const w = rewardGraphCanvas.width;
  const h = rewardGraphCanvas.height;
  const pad = 40;
  const graphW = w - pad * 2;
  const graphH = h - pad * 2;

  // clear
  rewardCtx.clearRect(0, 0, w, h);

  // background
  const bgGrad = rewardCtx.createLinearGradient(0, 0, 0, h);
  bgGrad.addColorStop(0, '#0f1a2e');
  bgGrad.addColorStop(1, '#0a1220');
  rewardCtx.fillStyle = bgGrad;
  rewardCtx.fillRect(0, 0, w, h);

  if(episodeRewards.length === 0){
    // show placeholder text
    rewardCtx.fillStyle = 'rgba(148,163,184,0.5)';
    rewardCtx.font = '14px sans-serif';
    rewardCtx.textAlign = 'center';
    rewardCtx.textBaseline = 'middle';
    rewardCtx.fillText('Start training to see reward progression', w/2, h/2);
    return;
  }

  // find min/max for scaling
  const maxReward = Math.max(...episodeRewards, 0);
  const minReward = Math.min(...episodeRewards, 0);
  const range = maxReward - minReward || 1;

  // draw axes
  rewardCtx.strokeStyle = 'rgba(99,179,237,0.3)';
  rewardCtx.lineWidth = 1;
  rewardCtx.beginPath();
  rewardCtx.moveTo(pad, pad);
  rewardCtx.lineTo(pad, h - pad);
  rewardCtx.lineTo(w - pad, h - pad);
  rewardCtx.stroke();

  // draw grid lines
  rewardCtx.strokeStyle = 'rgba(99,179,237,0.1)';
  rewardCtx.lineWidth = 1;
  for(let i = 0; i <= 5; i++){
    const y = pad + (graphH / 5) * i;
    rewardCtx.beginPath();
    rewardCtx.moveTo(pad, y);
    rewardCtx.lineTo(w - pad, y);
    rewardCtx.stroke();

    // y-axis labels
    const val = maxReward - (range / 5) * i;
    rewardCtx.fillStyle = 'rgba(148,163,184,0.8)';
    rewardCtx.font = '11px monospace';
    rewardCtx.textAlign = 'right';
    rewardCtx.textBaseline = 'middle';
    rewardCtx.fillText(val.toFixed(1), pad - 8, y);
  }

  // x-axis labels
  const numLabels = Math.min(10, episodeRewards.length);
  for(let i = 0; i <= numLabels; i++){
    const ep = Math.floor((episodeRewards.length - 1) * i / numLabels);
    const x = pad + (graphW * i / numLabels);
    rewardCtx.fillStyle = 'rgba(148,163,184,0.8)';
    rewardCtx.font = '11px monospace';
    rewardCtx.textAlign = 'center';
    rewardCtx.textBaseline = 'top';
    rewardCtx.fillText(ep, x, h - pad + 8);
  }

  // axis labels
  rewardCtx.fillStyle = 'rgba(0,212,255,0.9)';
  rewardCtx.font = 'bold 12px sans-serif';
  rewardCtx.textAlign = 'center';
  rewardCtx.fillText('Episode', w / 2, h - 10);

  rewardCtx.save();
  rewardCtx.translate(15, h / 2);
  rewardCtx.rotate(-Math.PI / 2);
  rewardCtx.fillText('Total Reward', 0, 0);
  rewardCtx.restore();

  // draw line graph
  rewardCtx.beginPath();
  rewardCtx.strokeStyle = '#00d4ff';
  rewardCtx.lineWidth = 2;

  episodeRewards.forEach((reward, idx) => {
    const x = pad + (graphW * idx / Math.max(episodeRewards.length - 1, 1));
    const y = h - pad - ((reward - minReward) / range) * graphH;

    if(idx === 0){
      rewardCtx.moveTo(x, y);
    } else {
      rewardCtx.lineTo(x, y);
    }
  });
  rewardCtx.stroke();

  // draw points
  episodeRewards.forEach((reward, idx) => {
    const x = pad + (graphW * idx / Math.max(episodeRewards.length - 1, 1));
    const y = h - pad - ((reward - minReward) / range) * graphH;

    rewardCtx.beginPath();
    rewardCtx.arc(x, y, 3, 0, Math.PI * 2);
    rewardCtx.fillStyle = '#00d4ff';
    rewardCtx.fill();
  });

  // draw moving average if enough data
  if(episodeRewards.length > 10){
    const windowSize = Math.min(10, Math.floor(episodeRewards.length / 5));
    rewardCtx.beginPath();
    rewardCtx.strokeStyle = '#10b981';
    rewardCtx.lineWidth = 2;
    rewardCtx.setLineDash([5, 3]);

    for(let i = windowSize - 1; i < episodeRewards.length; i++){
      const avg = episodeRewards.slice(i - windowSize + 1, i + 1).reduce((a, b) => a + b, 0) / windowSize;
      const x = pad + (graphW * i / Math.max(episodeRewards.length - 1, 1));
      const y = h - pad - ((avg - minReward) / range) * graphH;

      if(i === windowSize - 1){
        rewardCtx.moveTo(x, y);
      } else {
        rewardCtx.lineTo(x, y);
      }
    }
    rewardCtx.stroke();
    rewardCtx.setLineDash([]);
  }

  // legend
  const legendY = pad + 10;
  rewardCtx.strokeStyle = '#00d4ff';
  rewardCtx.lineWidth = 2;
  rewardCtx.beginPath();
  rewardCtx.moveTo(w - 180, legendY);
  rewardCtx.lineTo(w - 160, legendY);
  rewardCtx.stroke();
  rewardCtx.fillStyle = '#00d4ff';
  rewardCtx.font = '11px sans-serif';
  rewardCtx.textAlign = 'left';
  rewardCtx.fillText('Episode Reward', w - 155, legendY + 4);

  if(episodeRewards.length > 10){
    rewardCtx.strokeStyle = '#10b981';
    rewardCtx.lineWidth = 2;
    rewardCtx.setLineDash([5, 3]);
    rewardCtx.beginPath();
    rewardCtx.moveTo(w - 180, legendY + 20);
    rewardCtx.lineTo(w - 160, legendY + 20);
    rewardCtx.stroke();
    rewardCtx.setLineDash([]);
    rewardCtx.fillStyle = '#10b981';
    rewardCtx.fillText('Moving Avg', w - 155, legendY + 24);
  }
}

// UI updates: Q-table html and counters
function updateUI(){
  episodeEl.innerText = episode;
  stepEl.innerText = step;
  alphaVal.innerText = alphaSlider.value;
  gammaVal.innerText = gammaSlider.value;
  epsilonVal.innerText = epsilonSlider.value;
  speedVal.innerText = speedSlider.value;

  // calculate average reward
  if(episodeRewards.length === 0){
    avgRewardEl.innerText = '--';
  } else {
    const recentRewards = episodeRewards.slice(-10);
    const avg = recentRewards.reduce((a, b) => a + b, 0) / recentRewards.length;
    avgRewardEl.innerText = avg.toFixed(2);
  }

  // rebuild q-table body
  qTableBody.innerHTML = '';
  const actionSymbols = ['↑', '→', '↓', '←'];
  for(let r=0;r<ROWS;r++){
    for(let c=0;c<COLS;c++){
      const tr = document.createElement('tr');
      const tdState = document.createElement('td');
      tdState.innerText = `(${r},${c})`;
      tdState.style.fontWeight = '600';
      const tdVals = document.createElement('td');
      const div = document.createElement('div');
      div.className = 'cell-vals';
      Q[r][c].forEach((v,idx)=>{
        const vdiv = document.createElement('div');
        vdiv.className = 'val';
        // highlight best action
        const bestIdx = Q[r][c].indexOf(Math.max(...Q[r][c]));
        if(idx===bestIdx){
          vdiv.style.background = 'rgba(0,212,255,0.15)';
          vdiv.style.borderColor = 'rgba(0,212,255,0.4)';
          vdiv.style.fontWeight = '700';
        }
        vdiv.innerHTML = `<div style="font-size:14px;margin-bottom:2px">${actionSymbols[idx]}</div><div style="color:${v>=0?'#00d4ff':'#ef4444'}">${v.toFixed(2)}</div>`;
        div.appendChild(vdiv);
      });
      tdVals.appendChild(div);
      tr.appendChild(tdState);
      tr.appendChild(tdVals);
      qTableBody.appendChild(tr);
    }
  }
}

// loop control
function startLoop(){
  if(running) return;
  running = true;
  document.querySelector('.stats-grid').classList.add('running');
  const delay = parseInt(speedSlider.value);
  intervalId = setInterval(qStep, delay);
}
function pauseLoop(){
  running = false;
  document.querySelector('.stats-grid').classList.remove('running');
  clearInterval(intervalId);
  intervalId=null;
}

// one step
function oneStep(){ qStep(); }

// event listeners
startBtn.addEventListener('click', startLoop);
pauseBtn.addEventListener('click', pauseLoop);
resetBtn.addEventListener('click', reset);
oneStepBtn.addEventListener('click', oneStep);

policyRandom.addEventListener('click', ()=>{ epsilonSlider.value=1; epsilonVal.innerText=1; });
policyEps.addEventListener('click', ()=>{ epsilonSlider.value=0.3; epsilonVal.innerText=0.3; });
policyGreedy.addEventListener('click', ()=>{ epsilonSlider.value=0; epsilonVal.innerText=0; });

// fast training mode
fastTrainBtn.addEventListener('click', ()=>{
  // optimal settings for fast convergence
  alphaSlider.value = 0.5;
  gammaSlider.value = 0.95;
  epsilonSlider.value = 0.2;
  speedSlider.value = 10;
  updateUI();

  // auto-start if not running
  if(!running){
    startLoop();
  } else {
    // update interval with new speed
    clearInterval(intervalId);
    const delay = parseInt(speedSlider.value);
    intervalId = setInterval(qStep, delay);
  }
});

// slider live values
[alphaSlider,gammaSlider,epsilonSlider].forEach(s=>{
  s.addEventListener('input', ()=>{ updateUI(); });
});

// speed slider with dynamic update during training
speedSlider.addEventListener('input', ()=>{
  updateUI();
  if(running){
    // restart interval with new speed
    clearInterval(intervalId);
    const delay = parseInt(speedSlider.value);
    intervalId = setInterval(qStep, delay);
  }
});

// init
reset();
// draw initial once more after small delay to make canvas crisp on some screens
setTimeout(()=>{ draw(); updateUI(); drawRewardGraph(); },80);
