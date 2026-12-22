"""Prepare a local browser check of all report controls on a separate page."""
from Rays import OUT

CHECK=r"""
<script>
(async function(){
 const check=(x,label)=>{if(!x)throw Error(label)};
 let count=0;
 try {
  check(document.documentElement.dataset.ready==='yes','page initialization');
  for (const d of document.querySelectorAll('details')) d.open=true;
  for (const n of [8,16,32]) {
    document.querySelector('#lod button[data-value="'+n+'"]').click();
    check(state.n===n,'resolution');
    check($('restart').querySelectorAll('tbody tr').length===6,'restart ablation');
    check($('pairTable').querySelectorAll('tbody tr').length===7,'lagged covariance');
    check(document.querySelector('#lodCorrelation button[aria-pressed="true"]').dataset.value===String(n),'linked controls');
    for(const m of ['radiance','normal','diff','T']) for(const s of ['front','oblique']) for(const r of ['full','moment','calibrated4800']){
       state.mode=m;state.view=s;state.run=r;camera();
       check($('gallery').children.length===5&&$('comparison').children.length===5,'camera panels');
       check(!/undefined|NaN/.test($('gallery').innerText+$('nativeTable').innerText),'camera metrics');
       count++;
    }
    for(const v of ['X','Y','Z']){state.axis=v;curves();check($('curve').querySelectorAll('circle').length>=78,'curve points');count++}
    for(let i=0;i<6;i++)for(const m of $('mapMethod').options){
        $('window').value=String(i);$('mapMethod').value=m.value;rayPanel();
        check($('mapGallery').children.length===3&&!/undefined|NaN/.test($('mapGallery').innerText),'map panel');
        count++;
    }
    check(!/undefined|NaN/.test(document.body.innerText),'tables');
    check(document.body.scrollWidth<=innerWidth+2,'horizontal overflow');
  }
  refresh();
  $('gallery').querySelector('img').click();check($('zoom').open,'zoom');
  const images=[...document.images];
  for (const set of Object.values(D.images))for(const series of Object.values(set))for(const uri of Object.values(series)){
     const im=new Image();im.src=uri;images.push(im);
  }
  $('zoom').close();
  document.body.innerHTML='<h1>PASS '+count+' combinations at '+innerWidth+' px</h1>';
  await Promise.all(images.map(i=>i.decode().catch(()=>{throw Error(i.alt+' failed to decode')})));
  document.body.innerHTML+='<h2>Decoded '+images.length+' images</h2>';
 } catch(err) {
  document.body.innerHTML='<h1>FAIL '+err.message+'</h1><pre>'+err.stack+'</pre>';
 }
})();
</script>
"""
data=(OUT/'report.html').read_text(encoding='utf8')
(OUT/'test-ui.html').write_text(data.replace('</html>',CHECK+'</html>'),encoding='utf8')

# A standalone copy keeps the figure export controls out of the public report.
PANELS=r"""
<style>nav,header,footer{display:none}main{padding-top:18px}</style>
<script>
const panel=new URLSearchParams(location.search).get('panel');
for(const el of document.querySelectorAll('main section')){
    if(panel&&!panel.split(',').includes(el.id))el.style.display='none';
}
if(panel==='cases')$('calibration').parentNode.open=true;
</script>"""
(OUT/'panels.html').write_text(data.replace('</html>',PANELS+'</html>'),encoding='utf8')
