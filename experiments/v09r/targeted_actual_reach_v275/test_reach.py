import unittest
from reach import explore,Target

class Shape(unittest.TestCase):
    def test_search_never_expands_an_unvisited_pose_or_selected_terminal(self):
        def children(x):return [0,1] if x in (1,2) else []
        env={(1,0):0,(1,1):2,(2,0):3,(2,1):4}
        paid=[]
        def step(r,x,a,n):
            paid.append((x,a))
            y=env[x,a]
            return dict(id=str(n),point=y),y
        start=[(dict(id="root",point=1),1)]
        f=lambda _:0
        g=lambda q:q["point"]==4
        h=lambda x:abs(4-x)
        one,_,_=explore(start,lambda x:x,children,step,g,f,3,4)
        self.assertEqual(len(one["edges"]),3)
        self.assertFalse(one["hit"])
        two,yes,_=explore(start,lambda x:x,children,step,g,h,4,4)
        self.assertEqual(two["steps"],4)
        self.assertEqual(yes[0][1],4)
        self.assertEqual(paid,[(1,0),(1,1),(2,0),(1,0),(1,1),(2,0),(2,1)])

    def test_equal_budget_can_find_distinct_actual_branch(self):
        state={(1,0):8,(1,1):2,(2,0):9,(2,1):3,(8,0):0,(8,1):7}
        start=[(dict(id="root",point=1),1)]
        f=lambda x:[0,1] if x in (1,2,8) else []
        step=lambda r,x,a,n:(dict(id=str(n),point=state[x,a]),state[x,a])
        q=lambda w:w["point"]==3
        one,_,_=explore(start,lambda x:x,f,step,q,lambda x:0,4,3)
        two,yes,_=explore(start,lambda x:x,f,step,q,lambda x:abs(x-3),4,3)
        self.assertEqual(one["steps"],two["steps"])
        self.assertEqual(one["hit"],[])
        self.assertEqual(yes[0][1],3)

    def test_geometry_does_not_look_at_terminal_labels(self):
        class A:
            pair=("x","y")
            def outputs(self,x):return self.pair
        class Plain:
            def __init__(self,threshold):self.threshold=threshold
            def at(self,x):return "x" if x[0]<self.threshold else "y"
            def state(self):return {"rules":[{"test":(0,-1,2*self.threshold-1,True)}]}
        t=Target(A(),Plain(3),Plain(7),[{"atoms":[2],"y":2},{"atoms":[5],"y":0}])
        self.assertEqual(t.refs,[[5]])
        self.assertEqual(t.dist([3]),0.5)


if __name__=="__main__":unittest.main()
