// Treat one extended index finger as a 2D cursor, never a 3D grasp pose.
export function fingertip(hands) {
  if (hands.length !== 1) return null;
  const h = hands[0].map(({x,y})=>[640*x,480*y]);
  const dist = (a,b)=>Math.hypot(h[a][0]-h[b][0],h[a][1]-h[b][1]);
  const straight = i => dist(i,i+3) > .89*(dist(i,i+1)+dist(i+1,i+2)+dist(i+2,i+3))
    && dist(0,i+3)>dist(0,i+1);
  if (dist(5,17)<24 || !straight(5) || [9,13,17].filter(straight).length>1) return null;
  const [x,y] = h[8].map(Math.round);
  return x>=0 && x<640 && y>=0 && y<480 ? [x,y] : null;
}

export class Hold {
  update(point,now) {
    if (!point) { this.anchor=null; return 0; }
    if (!this.anchor || now-this.last>450 ||
        Math.hypot(point[0]-this.anchor[0],point[1]-this.anchor[1])>14) {
      this.anchor=point;
      this.start=now;
    }
    this.last=now;
    return Math.min(1,(now-this.start)/800);
  }
}

export function cue(text) {
  if (/\b(cancel|reset)\b/i.test(text)) return 'cancel';
  if (/\b(here|there)\b/i.test(text)) return 'target';
  if (/\b(this|that|pick)\b/i.test(text)) return 'source';
}

let model;
export async function listen(onText) {
  const audio=new AudioContext({sampleRate:16000});
  let stream,recognizer;
  function stop(){
    stream?.getTracks().forEach(track=>track.stop());
    recognizer?.remove();
    audio.close();
  }
  try {
    await audio.resume();
    model ??= await window.Vosk.createModel(location.origin+'/english.tar.gz');
    stream=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:true}});
    recognizer=new model.KaldiRecognizer(audio.sampleRate,JSON.stringify([
      'pick this up','pick that up','put it here','place it here','this','here','cancel','[unk]']));
    recognizer.on('partialresult',e=>onText(e.result.partial));
    recognizer.on('result',e=>onText(e.result.text,true));
    const processor=audio.createScriptProcessor(4096,1,1);
    processor.onaudioprocess=e=>recognizer.acceptWaveform(e.inputBuffer);
    audio.createMediaStreamSource(stream).connect(processor).connect(audio.destination);
    return stop;
  } catch(error) {stop();throw error;}
}
