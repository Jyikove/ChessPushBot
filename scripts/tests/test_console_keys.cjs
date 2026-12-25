// Run with: node --test scripts/tests/test_console_keys.cjs. No network or hardware.
const assert = require('node:assert/strict');
const test = require('node:test');
const vm = require('node:vm');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');

const page = readFileSync(join(__dirname, '../mac_console.html'), 'utf8');
const source = page.slice(page.lastIndexOf('<script>') + 8, page.lastIndexOf('</script>'));

// Execute the console's actual script. Time and HTTP completion are independently
// controlled, including responses arriving after a browser-side abort.
async function browser(mode='manual') {
  let now=0, timer=0;
  const pending = new Map(), requests = [], events = {}, nodes = {};
  const button = id => nodes[id] ??= {
    id, blur() {}, classList:{toggle() {},remove() {},add() {}},
    click() { if (!this.disabled) this.onclick(); }
  };
  function advance(delta=0) {
    const until=now+delta;
    while (true) {
      const item = [...pending.values()].sort((a,b)=>a.at-b.at)[0];
      if (!item || item.at>until) break;
      pending.delete(item.id);
      now=item.at;
      item.run();
    }
    now=until;
  }
  const world = {
    AbortController, crypto:{randomUUID:()=>'test'}, location:{hash:''},
    performance:{now:()=>now}, clearTimeout:id=>pending.delete(id),
    setTimeout(run,delay) {
      pending.set(++timer,{id:timer,at:now+delay,run});
      return timer;
    },
    window:{addEventListener:(name,fn)=>{events[name]=fn}},
    document:{
      hidden:false,hasFocus:()=>true,addEventListener:(name,fn)=>{events[name]=fn},
      getElementById:button,
      querySelectorAll:()=>['start','manual','quit','reset','stop','pause'].map(button)
    },
    calibrationPage(){},updateCalibration(){},updateOrbit(){},updateSettings(){},
    calibrationDisconnected(){},isCalPage:()=>false,
    fetch(url,options) {
      assert.equal(url,'control');
      return new Promise((resolve,reject) => {
        requests.push({...JSON.parse(options.body), signal:options.signal,
          async reply(code=200, statusMode=mode) {
            resolve({ok:code===200,status:code,json:async()=>({status:{
              mode:statusMode,ready:true,paused:false,camera_fps:15,processing_fps:13,
              heading_fps:100,elapsed:0,stamp:100+now/1000
            }})});
            await new Promise(r=>setImmediate(r));
          },
          async fail() {
            reject(Error('aborted'));
            await new Promise(r=>setImmediate(r));
          }
        });
      });
    }
  };
  vm.runInNewContext(source,world);
  const last=()=>requests.at(-1);
  assert.equal(last().command,'join');
  await last().reply();
  function key(name,down=true,extra={}) {
    events[down?'keydown':'keyup']({key:name,code:'Key'+name.toUpperCase(),preventDefault(){},...extra});
    advance();
  }
  return {events,key,advance,button,requests,last,world};
}

test('release is sent immediately before a slow W poll finishes, stale reply ignored',async()=>{
  const b=await browser();
  b.key('w');
  const moving=b.last();
  assert.equal(moving.keys,'w');
  b.advance(5);
  b.key('w',false);
  assert.ok(moving.signal.aborted);
  const stopped=b.last();
  assert.equal(stopped.keys,'');
  assert.ok(stopped.seq>moving.seq);
  await stopped.reply();
  await moving.reply(409);
  b.advance(65);
  assert.equal(b.last().keys,'');
  assert.ok(b.last().seq>stopped.seq);
});

test('IME, shortcut and edited field keyup cannot latch a direction',async()=>{
  for (const change of [{key:'Process'},{key:'Unidentified'},{key:'∑',altKey:true},
      {ctrlKey:true},{metaKey:true},{isComposing:true},{target:{closest:()=>true}},
      {key:'Unidentified',code:''}]) {
    const b=await browser();
    b.key('w',true,{key:'z',code:'KeyW'});
    assert.equal(b.last().keys,'w');
    b.key('w',false,change);
    assert.equal(b.last().keys,'');
  }
});

test('loss of focus, visibility, composition and navigation cancel all keys',async()=>{
  for (const event of ['blur','compositionstart','visibilitychange','hashchange','shortcut']) {
    const b=await browser();
    b.key('w');
    await b.last().reply();
    b.key('d');
    assert.equal(b.last().keys,'wd');
    if (event==='visibilitychange') b.world.document.hidden=true;
    if (event==='shortcut') b.key('Control',true,{ctrlKey:true});
    else b.events[event]();
    assert.equal(b.last().keys,'');
    await b.last().reply();
    b.key('w',true,{repeat:true});
    b.advance(65);
    assert.equal(b.last().keys,'');
  }
});

test('releasing only one physical key keeps the other direction',async()=>{
  const b=await browser();
  b.key('w');
  const prior=b.last();
  b.key('d');
  await prior.reply();
  b.advance();
  assert.equal(b.last().keys,'wd');
  b.key('d',false,{key:'Process'});
  assert.equal(b.last().keys,'w');
  b.key('w',false);
  assert.equal(b.last().keys,'');
});

test('a short press preempts a poll and is never replayed after its release',async()=>{
  const b=await browser();
  b.advance(65);
  const pending=b.last();
  b.key('w');
  const press=b.last();
  assert.ok(pending.signal.aborted);
  assert.equal(press.keys,'w');
  b.advance(10);
  b.key('w',false);
  assert.ok(press.signal.aborted);
  assert.equal(b.last().keys,'');
  await pending.fail();
  await press.reply();
  await b.last().reply();
  b.advance(65);
  assert.deepEqual(b.requests.filter(r=>r.keys),[press]);
});

test('another key cannot preempt a release, only the still-held direction follows',async()=>{
  for (const keep of [false,true]) {
    const b=await browser();
    b.key('w');
    b.key('w',false);
    const release=b.last();
    b.key('a');
    if (!keep) b.key('a',false);
    assert.equal(release,b.last());
    assert.ok(!release.signal.aborted);
    await release.reply();
    b.advance();
    assert.equal(b.last().keys,keep?'a':'');
  }
});

test('a failed release clears later presses and sends an empty retry',async()=>{
  const b=await browser();
  b.key('w');
  b.key('w',false);
  const release=b.last();
  b.key('a');
  await release.fail();
  b.advance(65);
  assert.ok(b.last().seq>release.seq);
  assert.equal(b.last().keys,'');
  assert.equal(b.last().command,'ping');
});

test('stops preempt other requests and failed stops retry before lease renewal',async()=>{
  for(const action of ['stop','pause','manual_off','quit']) {
    const b=await browser(action==='pause'?'task':'manual');
    b.button(action==='pause'?'manual':'reset').click();
    b.advance();
    const pending=b.last();
    assert.equal(pending.command,action==='pause'?'manual_on':'reset');
    b.button(action==='manual_off'?'manual':action).click();
    const stop=b.last();
    assert.ok(pending.signal.aborted);
    assert.equal(stop.command,action);
    await pending.fail();
    b.key('w');
    assert.equal(stop,b.last());
    await stop.fail();
    b.advance(65);
    assert.ok(b.last().seq>stop.seq);
    assert.equal(b.last().command,action);
    assert.equal(b.last().keys,'');
    await b.last().reply(200,'idle');
    b.advance(65);
    assert.equal(b.last().command,action==='quit'?'quit':'ping');
  }
});

test('a stronger stop wins and a stale response cannot restore the old request',async()=>{
  const b=await browser('task');
  b.button('pause').click();
  const pause=b.last();
  b.button('stop').click();
  assert.ok(pause.signal.aborted);
  const stop=b.last();
  b.button('pause').click();
  b.button('manual').click();
  await pause.reply();
  assert.equal(stop,b.last());
  assert.ok(!stop.signal.aborted);
  await stop.reply(200,'idle');
  b.advance(65);
  assert.equal(b.last().command,'ping');
});

test('failed handoff from automatic to manual sends a stop instead of renewing the task',async()=>{
  const b=await browser('task');
  b.advance(65);
  const poll=b.last();
  b.button('manual').click();
  assert.ok(poll.signal.aborted);
  assert.equal(b.last().command,'manual_on');
  await b.last().fail();
  b.advance(65);
  assert.equal(b.last().command,'stop');
});

test('a rejected session cannot retry a stop against another owner',async()=>{
  const b=await browser('task');
  b.button('pause').click();
  const denied=b.last();
  await denied.reply(409);
  b.advance(500);
  assert.equal(b.last(),denied);
  b.button('reconnect').click();
  b.advance();
  assert.equal(b.last().command,'reconnect');
});

test('missing keyup has a deadline, normal repeat can extend a single hold',async()=>{
  const b=await browser();
  b.key('k');
  for(let i=0;i<30;i++) {
    await b.last().reply();
    b.advance(200);
    b.key('k',true,{repeat:true});
    assert.equal(b.last().keys,'k');
  }
  b.advance(500);
  assert.equal(b.last().keys,'');
  await b.last().reply();
  b.key('k',true,{repeat:true});
  b.advance(65);
  assert.equal(b.last().keys,'');
});

test('no repeats or a repeating second key cannot keep a stale key active forever',async()=>{
  for(const chord of [false,true]) {
    const b=await browser();
    b.key('a');
    if(chord) {await b.last().reply();b.key('w')}
    for(let i=0;i<25;i++){
      await b.last().reply();
      b.advance(200);
      if(chord)b.key('w',true,{repeat:true});
    }
    assert.equal(b.last().keys,'');
  }
});

test('Stop, quit, keyboard takeover exit and task pause preempt an active poll',async()=>{
  for(const action of ['stop','quit','manual_off','pause']){
    const b=await browser(action==='pause'?'task':'manual');
    if(action==='pause')b.advance(65);
    else b.key('l');
    const pending=b.last();
    if(action==='manual_off')b.key('q');
    else if(action==='pause')b.key(' ',true,{code:'Space'});
    else b.button(action).click();
    assert.ok(pending.signal.aborted);
    assert.equal(b.last().command,action);
    assert.equal(b.last().keys,'');
  }
});
