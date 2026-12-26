PROJECT_TESTS = r'''
q = ["Ayesha", "Bilal", "Chen"]
orig = q.copy()
assert arrive(q, "Dana") == ["Ayesha", "Bilal", "Chen", "Dana"], "arrive should add the name at the end"
assert urgent(q, "Dana") == ["Dana", "Ayesha", "Bilal", "Chen"], "urgent should put the name first"
assert call_next(q) == ("Ayesha", ["Bilal", "Chen"]), "call_next should return the first name and the rest"
assert call_next([]) == (None, []), "call_next on an empty queue should return (None, [])"
assert leave(q, "Bilal") == ["Ayesha", "Chen"], "leave should remove the name"
assert leave(q, "Zara") == q and leave(q, "Zara") is not q, "leave with a missing name should return a copy"
assert position(q, "Chen") == 3 and position(q, "Zara") is None, "position counts from 1, None if missing"
assert busiest_hour([9, 9, 10, 11, 9, 10]) == 9, "9 has three arrivals"
assert busiest_hour([11, 10, 10, 11]) == 10, "a tie goes to the earlier hour"
assert q == orig, "your functions changed the queue they were given"
'''
REFERENCE = r'''
def arrive(queue, name): return queue + [name]
def urgent(queue, name): return [name] + queue
def call_next(queue): return (queue[0], queue[1:]) if queue else (None, [])
def leave(queue, name): return [n for n in queue if n != name]
def position(queue, name): return queue.index(name) + 1 if name in queue else None
def busiest_hour(arrivals): return min(set(arrivals), key=lambda h: (-arrivals.count(h), h))
'''
if __name__=='__main__':
    ns={}; exec(REFERENCE,ns); exec(PROJECT_TESTS,ns); print('project reference passes')
    ns={}; 
    try: exec("def arrive(q,n):\n q.append(n); return q\n",ns); exec(PROJECT_TESTS,ns); print('BAD: weak passes')
    except Exception as e: print('weak solution fails:',type(e).__name__)
