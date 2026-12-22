// Used only in the local offline report regression check.
(() => {
  const requireState = (flag, msg) => { if (!flag) throw new Error(msg) }
  const choose = (key, i) => el(key).children[i].click()
  let count = 0
  try {
    requireState(document.body.dataset.status === 'ready', 'incomplete page')
    for (const [li,l] of L.entries()) {
      choose('levels',li)
      for (const [ai,a] of A.entries()) {
        choose('angles',ai)
        for (const [ti,t] of T.entries()) {
          choose('depths',ti)
          const imgs=el('images').querySelectorAll('img')
          const values=el('images').querySelectorAll('.val b')
          requireState(imgs.length===4 && values.length===4,'missing transport card')
          requireState(el('curve').querySelectorAll('polyline').length===4,'curve')
          requireState(el('curveTable').querySelector('tbody tr.active td').textContent===mm(t),'thickness')
          for (let i=0;i<4;i++) {
            requireState(values[i].textContent===pct(val(l,a,t,i)),'measurement')
            requireState(imgs[i].src.startsWith('data:image/png;base64,'),'invalid image')
          }
          count++
        }
      }
    }
    for (const [li,l] of L.entries()) {
      choose('lightLevels',li)
      for (const [ai,a] of [0,20].entries()) {
        choose('lightAngles',ai)
        const pics=el('photogrid').querySelectorAll('img')
        requireState(pics.length===3 && pics[2].src===D.reflect[a]['dual'+l],'reflection')
        count++
      }
    }
    for(const [i,ax] of ['Z','X','Y'].entries()) {
      choose('axes',i)
      for (let k=0;k<20;k++) {
        el('cut').value=k
        el('cut').dispatchEvent(new Event('input'))
        requireState(el('slice').src===D.sections[ax][k].url,'section')
        count++
      }
    }
    requireState(D.batch.length===16 && D.batchScore.length===8,'missing cohort')
    requireState(document.documentElement.scrollWidth<=window.innerWidth+1,'viewport overflow')
    document.documentElement.innerHTML='<body>PASS '+count+' states</body>'
  } catch (error) {
    document.documentElement.innerHTML='<body>FAIL '+error.message+'</body>'
  }
})()
