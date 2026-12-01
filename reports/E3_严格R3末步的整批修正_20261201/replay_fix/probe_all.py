exec(open(__file__.replace("probe_all.py","probe.py")).read().split("for optimize in")[0])
for opt in [True,False]:
    cup=reader().eval()
    for p in cup.parameters():p.requires_grad_(False)
    with torch.jit.optimized_execution(opt):
        for j in range(4):
            value(cup,5,True)
        print(opt,[i for i in range(40) if value(cup,i,True)!=0],flush=True)
