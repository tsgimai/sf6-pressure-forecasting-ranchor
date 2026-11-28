CONDS=[(0.,0),(500.,1),(500.,2),(500.,3),(1000.,1),(1000.,2),(1000.,3)]
def errors(sc):
    e=np.zeros((7,432))
    for i,(amp,d) in enumerate(CONDS):
        for at,sgn in zip(sc['starts'],sc['signs']):e[i,at:at+d]+=amp*sgn
    return e
