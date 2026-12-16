"""Reproduce display summaries, no external data."""
import json
from recovery import zero_sum_limits, constrained_recovery


def main():
    rows = []
    for T,a,R,B in [(4,1.,.6,0.),(4,1.,.6,1.),(4,1.,.6,3.),(2,1.,.25,0.),
                    (5,1.,.65,0.),(5,1.,.65,1.5),(5,1.,.65,4.)]:
        v=zero_sum_limits(T,a,R,B)
        rows.append(dict(T=T,a=a,R=R,B=B,fixed=v.fixed,lower=v.lower,upper=v.upper,
                         midpoint=v.center,radius=v.radius))
    graph=[]
    for delta,L in [(0.,0.),(0.,.15),(.15,.15),(.4,.4)]:
        r,z,ij=constrained_recovery([0,.4,.8],[.2,.6,1],[(0,1,delta),(1,2,L)])
        graph.append(dict(delta=delta,L=L,radius=r,score=list(z),witness=list(ij)))
    print(json.dumps(dict(synthetic_only=True,coupled_cases=rows,stability_graph=graph),
                     indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
