from panelA import labels,np
def grade(row):
 ys=[];steps=0
 for t in range(501,525):
  y,n=labels((row['r'],0,row['z']),row['Q'],t);steps+=n;ys.append(y)
 return np.array(ys),steps
