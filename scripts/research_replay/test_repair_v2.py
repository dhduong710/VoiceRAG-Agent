import unittest
from types import SimpleNamespace
from query_repair_v2 import repair_detailed
from benchmark_human_retrieval_v2 import evaluate

class RepairV2Test(unittest.TestCase):
    def test_expected(self):
        cases=[
          ("Địp lên link học đặc trưng từ dư liệu", "Deep Learning học đặc trưng từ dư liệu"),
          ("miền giá trị của SIG MOI là gì?", "miền giá trị của sigmoid là gì?"),
          ("Vì sao thay sích moi bằng tanh chưa loại bỏ được Vanishing Radiant?", "Vì sao thay sigmoid bằng tanh chưa loại bỏ được vanishing gradient?"),
          ("0 bắt đình trong convolution", "0 padding trong convolution"),
          ("Auto encoder học đặc trưng", "Autoencoder học đặc trưng"),
          ("So với dynamic wrap, static wrap có lợi thế gì khi lặp phép tính?", "So với Dynamic graph, Static graph có lợi thế gì khi lặp phép tính?"),
        ]
        for src,dst in cases:
            with self.subTest(src=src):
                x=repair_detailed(src,[])
                self.assertEqual(x.prepared.transcript,src)
                self.assertEqual(x.prepared.query,dst)
                self.assertEqual(x.decision,"repair")
                self.assertEqual(repair_detailed(dst,[]).prepared.query,dst)
    def test_keep(self):
        for src in ("ANN dùng trạng thái hiện tại", "U-Net được mô tả", "Tăng giá trị đầu vào", "Baby U là tên người", "Rockout là gì?", "Tôi muốn phát âm sig moi", "Hãy subscribe cho kênh", "Địp lên link", "CNN là gì?", "Với ảnh 7N7 và Stry 1"):
            with self.subTest(src=src):
                self.assertEqual(repair_detailed(src,[]).prepared.query,src)
    def test_max_edits(self):
        t="Trong mô hình, sig moi và sức moi và sích moi có giá trị nào?"
        self.assertEqual(repair_detailed(t,[]).prepared.query,t)
    def test_fixture(self):
        qas={"q":{"question_id":"q","question_text":"GOLD REFERENCE","proposed_gold_chunk_ids":["c"],"answerable":True,"category":"factual"}}
        audio=[{"question_id":"q","audio_id":"a","condition":"clean-original"}]
        outputs={"a":{"transcript":"miền giá trị của SIG MOI là gì?","status":"ok"}}
        calls=[]
        def retrieve(q,k):
            calls.append(q)
            return [SimpleNamespace(chunk_id="c" if "sigmoid" in q else "x")]
        rows=evaluate(qas,audio,outputs,retrieve,repair_detailed)
        self.assertEqual(calls,["GOLD REFERENCE","miền giá trị của SIG MOI là gì?","miền giá trị của sigmoid là gì?"])
        self.assertEqual([r["hit_at_5"] for r in rows],[0,0,1])
if __name__=="__main__":unittest.main()
