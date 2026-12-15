from voicerag.rag.robust_retrieval import CharIndex, fuse, fold


def test_accent_and_small_corruption():
    idx=CharIndex([{'chunk_id':'a','text':'Hàm sigmoid và gradient'}, {'chunk_id':'b','text':'Mạng tích chập kernel'}])
    assert fold('Đầu vào')=='dau vao'
    assert idx.rank('ham sigmoi gradient')[0]=='a'
    assert idx.rank('')==[]


def test_fusion_consensus_and_duplicates():
    assert fuse(['x','a','a'], ['a','y'])[0]=='a'
    assert fuse([],['b','a'])==['b','a']
    assert fuse([],[])==[]
