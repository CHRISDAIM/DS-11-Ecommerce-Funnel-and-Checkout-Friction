import pandas as pd
from funnel import sessionize,stages

def test_same_item_and_order():
    d=pd.DataFrame([(1,1,'view',7),(2,1,'addtocart',8),(3,1,'transaction',8),(4,1,'transaction',7),(5,1,'addtocart',7)],columns=['timestamp','visitorid','event','itemid'])
    f=stages(sessionize(d))
    assert f.cart_t.notna().sum()==1
    assert f.ordered_t.notna().sum()==0
    assert f.buy_after_view.notna().sum()==1
