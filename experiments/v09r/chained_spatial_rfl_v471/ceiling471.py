"""Eligibility correction: a shuffled-only anchor is not an attainable action of the truthful receipt."""
def own(f,i):
 p=f['pre']['p'][0];v=f['v'];r=f['pairs'][i][1]['spatial'];centers={tuple(v['end']),tuple(r[-1][2:4]),next((tuple(row[:2]) for row in reversed(r) if row[6]),tuple(r[-1][2:4]))}
 return lambda q:q[0]==p and (q[3]<16 or tuple(q[1:3]) in centers)

