"""Local-only recorder. Each consenting speaker reads their assigned question list."""
import argparse,json,re,secrets
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlsplit
from p5_prepare import BASE,load
HTML='''<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>P5 Voice recording</title><style>body{font:17px system-ui;max-width:760px;margin:40px auto;padding:0 20px;line-height:1.5}button,select{font:inherit;padding:10px;margin:5px}#question{font-size:24px;margin:25px 0}#status{white-space:pre-wrap}audio{width:100%}</style><h1>VoiceRAG – P5 recording</h1><p>Thu âm tại máy local, mỗi câu một file. Chỉ thu nếu bạn đồng ý dùng bản ghi cho đánh giá nội bộ. Không đọc ID câu hỏi.</p><label><input id="consent" type="checkbox"> Tôi đồng ý tham gia thu âm đánh giá nội bộ và chưa tham gia bộ audio cũ.</label><p>Người nói: <select id="speaker"><option>P5S01</option><option>P5S02</option></select> <button id="load">Mở danh sách</button></p><p id="progress"></p><p id="question"></p><button id="start" disabled>Bắt đầu thu</button><button id="stop" disabled>Dừng</button><button id="save" disabled>Lưu & câu tiếp</button><button id="redo" disabled>Thu lại</button><audio id="preview" controls></audio><p id="status"></p><script>
const token=__TOKEN__, plan=__PLAN__;let rows=[],row=null,rec=null,stream=null,blob=null,parts=[],busy=false;const $=id=>document.getElementById(id);const msg=t=>$('status').textContent=t;
function reset(){blob=null;$('preview').removeAttribute('src');$('preview').load();$('start').disabled=!row;$('stop').disabled=true;$('save').disabled=true;$('redo').disabled=true;}
async function next(){const r=await fetch('/done',{cache:'no-store'});if(!r.ok)throw Error('Không lấy được danh sách');let done=new Set(await r.json());row=rows.find(x=>!done.has(x.audio_id));$('progress').textContent=rows.filter(x=>done.has(x.audio_id)).length+' / '+rows.length+' đã lưu';$('question').textContent=row?row.reference_transcript:'Đã hoàn thành người nói này.';reset();}
$('load').onclick=async()=>{if(busy||rec?.state==='recording')return;if(!$('consent').checked){msg('Cần đồng ý trước khi thu.');return;}rows=plan.filter(x=>x.speaker_code===$('speaker').value);await next();msg('');};
$('start').onclick=async()=>{if(!row||busy||!$('consent').checked||rec?.state==='recording')return;busy=true;$('start').disabled=true;$('load').disabled=true;try{stream=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:false,noiseSuppression:false,autoGainControl:false}});rec=new MediaRecorder(stream);parts=[];rec.ondataavailable=e=>{if(e.data.size)parts.push(e.data);};rec.onstop=()=>{blob=new Blob(parts,{type:rec.mimeType});stream.getTracks().forEach(t=>t.stop());$('preview').src=URL.createObjectURL(blob);$('save').disabled=false;$('redo').disabled=false;$('stop').disabled=true;msg('Nghe lại nếu cần, sau đó lưu hoặc thu lại.');};rec.start();$('stop').disabled=false;msg('Đang thu âm...');}catch(e){msg(String(e));$('start').disabled=false;$('load').disabled=false;}finally{busy=false;}};
$('stop').onclick=()=>{if(rec?.state==='recording'){rec.stop();$('stop').disabled=true;}};
$('redo').onclick=()=>{if(!busy){reset();$('load').disabled=false;msg('Sẵn sàng thu lại.');}};
$('save').onclick=async()=>{if(!blob||busy||!row||!$('consent').checked)return;busy=true;$('save').disabled=true;try{const r=await fetch('/save/'+encodeURIComponent(row.audio_id),{method:'POST',headers:{'X-Recording-Token':token,'Content-Type':blob.type||'application/octet-stream'},body:blob});if(!r.ok)throw Error(await r.text());await next();$('load').disabled=false;msg('Đã lưu local.');}catch(e){msg(String(e));$('save').disabled=false;}finally{busy=false;}};
</script></html>'''

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--port',type=int,default=8765);a=p.parse_args();_,_,plan=load(); incoming=BASE/'incoming';incoming.mkdir(parents=True,exist_ok=True);allowed={r['audio_id'] for r in plan};token=secrets.token_urlsafe(32);page=HTML.replace('__TOKEN__',json.dumps(token)).replace('__PLAN__',json.dumps(plan,ensure_ascii=False).replace('<','\\u003c')).encode();
    class Handler(BaseHTTPRequestHandler):
        def send(self,status,body,kind='text/plain; charset=utf-8'):
            self.send_response(status);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(body)
        def do_GET(self):
            path=urlsplit(self.path).path
            if path=='/':self.send(200,page,'text/html; charset=utf-8')
            elif path=='/done':self.send(200,json.dumps(sorted({p.stem for p in incoming.iterdir() if p.is_file() and p.stem in allowed})).encode(),'application/json')
            else:self.send(404,b'Not found')
        def do_POST(self):
            match=re.fullmatch(r'/save/([A-Za-z0-9_]+)',self.path)
            if self.headers.get('X-Recording-Token')!=token or not match or match[1] not in allowed:self.send(403,b'Forbidden');return
            aid=match[1];typ=self.headers.get('Content-Type','').split(';')[0];ext={'audio/webm':'.webm','audio/ogg':'.ogg','audio/mp4':'.m4a','audio/wav':'.wav'}.get(typ)
            try:n=int(self.headers.get('Content-Length','0'))
            except ValueError:n=0
            if not ext or not 1024<=n<=20*1024*1024:self.send(400,b'Invalid audio size or format; use Chrome/Edge');return
            if any(incoming.glob(aid+'.*')):self.send(409,b'Recording already exists; no overwrite');return
            body=self.rfile.read(n)
            if len(body)!=n:self.send(400,b'Incomplete body');return
            try:
                with (incoming/(aid+ext)).open('xb') as f:f.write(body)
            except FileExistsError:self.send(409,b'Already saved');return
            self.send(200,b'Saved')
    server=ThreadingHTTPServer(('127.0.0.1',a.port),Handler);print(f'Open http://127.0.0.1:{a.port} on this computer. Ctrl+C to stop.',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
if __name__=='__main__':main()
