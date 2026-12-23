import test from 'node:test';
import assert from 'node:assert/strict';
import {cue, Hold, fingertip} from '../src/robot_manipulator/assistant/pointing.mjs';

test('one visible index, rejecting open palm and ambiguous hands',()=>{
  const hand=Array.from({length:21},()=>({x:.5,y:.8}));
  const extend=(i,x)=>{
    for(let j=0;j<4;j++) hand[i+j]={x,y:.7-j*.1};
  };
  extend(5,.4);
  assert.deepEqual(fingertip([hand]),[256,192]);
  assert.equal(fingertip([hand,hand]),null);
  extend(9,.5);
  extend(13,.6);
  assert.equal(fingertip([hand]),null);
});
test('motion, missing hand and camera gaps reset dwell',()=>{
  const h=new Hold();
  for(const t of [0,200,400,600,800]) assert.equal(h.update([10,10],t),t/800);
  assert.equal(h.update([10,10],1500),0);
  assert.equal(h.update([90,10],1600),0);
  h.update(null,1700);
  assert.equal(h.update([90,10],1800),0);
});
test('resolve cues from streaming phrases',()=>{
  assert.equal(cue('pick this up'),'source');
  assert.equal(cue('pick this up and place it here'),'target');
  assert.equal(cue('cancel this'),'cancel');
  assert.equal(cue('something else'),undefined);
});
