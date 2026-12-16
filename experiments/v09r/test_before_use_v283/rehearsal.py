"""Separately value information to buy and the eventual action to adopt."""
from collections import defaultdict

from prospective import prepare, forecast, fit_current, fit_response
from observed_law import code, relation


def oriented(row, a, b):
    x, y = row["req"] if row["programs"] == (a,b) else row["req"][::-1]
    return code(x), code(y)


def claims(lab, epoch=None):
    proposals = []
    for key, known in lab.index.items():
        if epoch is not None and not any(r["cycle"]==epoch and r["kind"]=="practice" for r in known):
            continue
        for a,b in (key,key[::-1]):
            support = tuple(r["id"] for r in known if relation(*oriented(r,a,b))==2)
            if support:
                proposals.append(dict(a=a,b=b,gate=lab.gates.get(key),support=support))
    return proposals


def estimate(clause, contexts, paired, x, left):
    base = prepare(clause,contexts,paired)
    c = forecast(base,x)
    a,b,g = clause["a"],clause["b"],clause["gate"]
    actual = [(r["x"],*oriented(r,a,b)) for r in paired]
    gain = 0.
    for k in range(4):
        after_current = fit_current(contexts+[(x,k)],g)
        no_rehearsal = forecast({"current":after_current,"response":base["response"]},x)["advantage"]
        for v,p in enumerate(c["joint"][k]):
            possible = fit_response(actual+[(x,k,v)],g)
            value = forecast({"current":after_current,"response":possible},x)["advantage"]
            gain += p*abs(value-no_rehearsal)
    return dict(ranking=gain/left, expected_revision=gain, present_advantage=c["advantage"],
                forecast_current_both=c["incumbent"][3], support=clause["support"],
                completed_current_both=sum(k==3 for _,k,_ in actual))


def eligible(lab, actor, fresh):
    known = defaultdict(list)
    for c in claims(lab):
        known[c["a"]].append(c)
    menu = []
    for raw,w in fresh:
        point = raw["point"]
        if point is None:
            continue
        u = actor.at(point)
        now = {q for q,_ in lab.offers(u,f'precommit/{raw["id"]}',True)}
        for rec in known.get(u,[]):
            v = rec["b"]
            if v in now:
                menu.append((raw,w,rec))
    return menu


def nominate(lab, memory, actor, fresh, informed, rng, horizon):
    menu = eligible(lab,actor,fresh)
    if not menu:
        return None

    def read(row):
        raw,_,rec = row
        pair = tuple(sorted((rec["a"],rec["b"])))
        return estimate(rec, memory.samples(lab,rec["a"],True),lab.index[pair],
                        raw["point"]["atoms"],horizon-raw["at"])

    if informed:
        vals = [read(t) for t in menu]
        j = max(range(len(menu)),key=lambda j:round(vals[j]["ranking"],14))
        return menu[j],j,len(menu),vals[j]
    j = rng.randrange(len(menu))
    return menu[j],j,len(menu),read(menu[j])
