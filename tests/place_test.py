"""The placement test: passes part 1, fails part 2, and checks what the student sees."""
from appmock import app
with app(1280, 900) as pg:
    pg.goto(pg.base + '/#/study/dl-start'); pg.wait_for_selector('#study .pager', state='attached'); txt = lambda k: pg.evaluate("k=>document.querySelector(`.subtest[data-sub=p${k}]`).innerText||document.querySelector(`.subtest[data-sub=p${k}]`).textContent", k)
    assert 'opens when you pass' in txt(2)
    def part(k, right):
        pg.evaluate("k=>document.querySelector(`.subtest[data-sub=p${k}] .go`).click()", k); qs = pg.evaluate('()=>window.__lastTest'); assert len(qs) == 20
        for q in qs: pg.evaluate("([k,a])=>{const r=document.querySelector(`.subtest[data-sub=p${k}]`);r.querySelector(`.choice[data-j=\"${a}\"]`).click();r.querySelector('.nextq').click()}", [k, q['a'] if right else (q['a'] + 1) % 4])
        pg.wait_for_function("k=>document.querySelector(`.subtest[data-sub=p${k}] .score`)", arg=k)
    part(1, True); assert 'one try' in txt(2) and pg.evaluate("()=>!!document.querySelector('.subtest[data-sub=p2] .go')")
    part(2, False); t = txt(2); assert 'start is Module 2' in t and 'try left' not in t and 'locked' not in t, t[:300]
    assert not pg.evaluate("()=>!!document.querySelector('.subtest[data-sub=p2] .again')")
    pg.reload(); pg.wait_for_selector('#study .pager', state='attached'); assert 'Go on to the next part' in txt(1) and 'start is Module 2' in txt(2) and 'opens when' in txt(3)
    assert not pg.errs, pg.errs; print('placement test ok')
