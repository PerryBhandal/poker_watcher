const $ = id => document.getElementById(id)
const suits = {'?':'',s:'♠',h:'♥',d:'♦',c:'♣'}
const face = c => c[0]==='T'?'10':c[0]
const color = c => 'dh'.includes(c[1])?'red':''
const chips = n => n==null?'—':n.toLocaleString()
const short = cards => cards.map(c=>`<em class="${color(c)}">${face(c)}${suits[c[1]]}</em>`).join(' ')
function deal(id,n,cards){
  $(id).innerHTML=Array.from({length:n},(_,i)=>cards[i]?
    `<div class="card dealt ${color(cards[i])}">${face(cards[i])}<span>${suits[cards[i][1]]}</span></div>`:'<div class="card"></div>').join('')
}
function formatAdvice({advice:a,price,players,street}){
  const stats=`${a.equity}% equity · ${a.odds}% required`
  const amount=a.raise_by??a.bet
  if(amount==null){
    return `<b>${a.action}</b>${a.reason}<br><span class="small">${stats} · ${chips(price)} to call</span>`
  }
  const label=a.raise_by!=null||street==='Preflop'?'Raise by':'Bet'
  const total=price+amount
  const allIn=total===players.at(-1).stack
  const breakdown=price?`${chips(price)} to call · ${chips(total)} total now`:''
  const detail=[breakdown,allIn?'All-in':''].filter(Boolean).join(' · ')
  return `<b>${label} ${chips(amount)} ${amount===1?'chip':'chips'}</b>`+
    (detail?`<div>${detail}</div>`:'')+
    `<span class="small">${a.reason}<br>${stats}</span>`
}
let previous=''
let latest, view=0
function show(data, picked){
  if(picked!==undefined) view=picked
  else if(!latest || latest.selected!==data.selected || latest.tables.length!==data.tables.length) view=data.selected
  latest=data
  const multi=data.tables.length===2
  const s={...data,...data.tables[view]}
  const hidden=multi && view!==data.selected
  $('tabs').replaceChildren(...(multi?data.tables:[]).map(t=>{
    const button=document.createElement('button')
    button.setAttribute('aria-pressed',String(t.index===view))
    const time=t.age===null?'Awaiting view':t.age<60?t.age+'s ago':Math.floor(t.age/60)+'m ago'
    const badge=t.live?'● Live':time
    const summary=t.number?'Hand '+t.number+' · '+t.street+' · Pot '+chips(t.pot):'No confirmed hand'
    button.innerHTML=(t.icon?'<img alt="" src="data:image/jpeg;base64,'+t.icon+'">':'')+
      '<div>Table '+(t.index+1)+'<span>'+summary+'</span></div><small class="'+(t.live?'active':'')+'">'+badge+'</small>'
    button.onclick=()=>show(latest,t.index)
    return button
  }))
  $('new').textContent=multi?'Start new game · T'+(view+1):'＋  Start new game'
  $('adviceTitle').textContent='Practice advice'+(multi?' · T'+(view+1):'')
  $('hint').textContent=hidden?'This table is hidden in Discord. Tracking resumes when it is selected.':s.status
  if(hidden)s.preview=null

  $('target').textContent=data.target
  $('status').textContent=s.status
  $('light').className=data.live?'on':''
  $('pause').textContent=s.running?'Pause':'Resume'
  $('practice').setAttribute('aria-checked',String(s.practice))
  $('number').textContent='Hand '+(s.number||'—')
  $('street').textContent=s.live?s.street:s.age===null?'Awaiting view':'Last seen · '+s.street
  $('caption').textContent=s.pending?'Reading cards…':'Your cards'
  $('pot').textContent=chips(s.pot)
  deal('board',5,s.board)
  deal('hand',2,s.hand)
  $('players').replaceChildren(...s.players.map((p,i)=>{
    let row=document.createElement('div')
    row.className='row'
    row.innerHTML='<span class="avatar"></span><span></span><small class="small"></small><b></b>'
    row.children[0].textContent=p.name.charAt(0).toUpperCase()||i+1
    row.children[1].textContent=p.name||(s.players.length===3?['Left seat','Right seat','Bottom seat'][i]:'Seat '+(i+1))
    row.children[2].textContent=i===s.players.length-1?'You':''
    row.children[3].textContent=chips(p.stack)
    return row
  }))
  $('preview').hidden=!s.preview
  $('hint').hidden=!!s.preview
  if(s.preview)$('preview').src='data:image/jpeg;base64,'+s.preview
  $('history').innerHTML=s.history.map(h=>`<div class="row">#${h.number} <strong>${h.street}</strong><span>${short(h.hand)}</span> · <span>${short(h.board)}</span><b>Pot ${chips(h.pot)}</b></div>`).join('')||'Completed hands will appear here automatically.'
  if(s.advice)$('advice').innerHTML=formatAdvice(s)
  else $('advice').textContent=hidden?'Waiting for this table to return.':
    !s.practice?'Off · Tracking only':!s.live?s.status:s.advice_wait||'Confirming the action.'
  $('library').textContent='Card library · '+s.labels.length+'/52'
  if(previous!==s.labels.join()){
    previous=s.labels.join()
    $('grid').innerHTML=[...'shdc'].flatMap(u=>[...'A23456789TJQK'].map(r=>{
      const c=r+u
      return `<div>${s.labels.includes(c)?'<img alt="'+c+'" src="/cards/'+c+'">':''}${face(c)}${suits[u]}</div>`
    })).join('')
  }
}
let request=0
async function refresh(action){
  const current=++request
  try{
    let res=await fetch(action?'/control/'+action+'?table='+(action==='pause'?0:view):'/state',action?{method:'POST',headers:{'X-Watcher':'1'}}:{})
    let s=await res.json()
    if(current===request)show(s)
  }catch{
    $('status').textContent='Disconnected · Restart the watcher'
    $('light').className=''
    $('advice').textContent='Offline'
  }
}
for(let id of ['pause','new','practice'])$(id).onclick=()=>refresh(id)
$('library').onclick=()=>$('deck').showModal()
refresh()
setInterval(()=>refresh(),700)
