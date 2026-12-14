from pathlib import Path
import sys
import tempfile
import unittest
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'src'))
from quantiser import VectorQuantizer
from vqvae import VQVAE
from rvq_vae import RVQVAE
from ms_rvq_vae import MSRVQVAE
from multiscale_quantiser import MultiscaleResidualVectorQuantizer
from tests.quantization_checks import verify_multiscale


class ArchitectureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_mathematical_and_gradient_checks(self):
        checks=verify_multiscale()
        self.assertTrue(all(value for value in checks.values() if isinstance(value,bool)))

    def test_all_three_models_step_and_indices_only(self):
        torch.manual_seed(42)
        configs=dict(vocab_size=17,embedding_dim=4,hidden_dim=8,num_embeddings=5)
        models=[VQVAE(**configs),RVQVAE(**configs,num_quantizers=2),MSRVQVAE(**configs,scales=(2,4,8))]
        x=torch.randint(0,17,(2,8))
        for model in models:
            with self.subTest(model=type(model).__name__):
                logits,indices,loss=model(x)
                codes=indices if isinstance(indices,list) else ([indices] if indices.ndim==2 else list(indices.unbind(-1)))
                books=list(model.quantizer.quantizers) if hasattr(model.quantizer,'quantizers') else [model.quantizer]
                parts=[book.codebook(code) for book,code in zip(books,codes)]
                if isinstance(model,MSRVQVAE):
                    parts=[model.quantizer.upsample(p,8) for p in parts]
                self.assertTrue(torch.allclose(model.decoder(sum(parts)),logits,atol=1e-6))
                self.assertEqual(tuple(logits.shape),(2,8,17))
                before=model.encoder.embedding.weight.detach().clone()
                optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4)
                loss.backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
                optimizer.step()
                self.assertFalse(torch.equal(before,model.encoder.embedding.weight))

    def test_four_scale_gradient_routing_and_archive(self):
        q=MultiscaleResidualVectorQuantizer((1,2,4,8),5,4)
        z=torch.randn(2,8,4,requires_grad=True)
        quantized,indices,loss=q(z)
        cotangent=torch.randn_like(z)
        (quantized*cotangent).sum().backward(retain_graph=True)
        self.assertTrue(torch.equal(z.grad,cotangent))
        self.assertTrue(all(stage.codebook.weight.grad is None for stage in q.quantizers))
        loss.backward()
        self.assertTrue(all(stage.codebook.weight.grad.norm()>0 for stage in q.quantizers))
        self.assertEqual([list(i.shape) for i in indices],[[2,1],[2,2],[2,4],[2,8]])
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'indices.pt'
            torch.save({'indices':indices},path)
            restored=torch.load(path,weights_only=True)['indices']
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(indices,restored)))

    def test_saved_tokenizer_unicode_roundtrip(self):
        from tokenizers import Tokenizer
        tokenizer=Tokenizer.from_file(str(ROOT/'artifacts/tokenizer_fast_32000.json'))
        self.assertEqual(tokenizer.get_vocab_size(),32000)
        for text in ('Hello, world!','  spaces\nand tabs\t','caf\u00e9 \U0001f600'):
            self.assertEqual(tokenizer.decode(tokenizer.encode(text).ids),text)


if __name__=='__main__':
    unittest.main()
