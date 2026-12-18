from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.preprocess import CHUNK_SIZE, is_junk, make_chunks

CONCLUSION = (
    "We have shown that the coherence of the two-level system decays faster when the coupling to the bath "
    "is strong. The decay can be slowed down by a sequence of control pulses, as long as the time between two "
    "pulses is shorter than the correlation time of the bath. This makes the method useful for real devices."
)
THANKS = "We thank A. Smith and B. Jones for useful discussions. This work was supported by NSF grant 12345."
REFERENCES = (
    "[1] P. W. Shor, Phys. Rev. A 52, 2493 (1995). [2] A. M. Steane, Phys. Rev. Lett. 77, 793 (1996). "
    "[3] W. H. Zurek, Rev. Mod. Phys. 75, 715 (2003). [4] L. Viola and S. Lloyd, Phys. Rev. A 58, 2733 (1998). "
    "[5] D. Gottesman, arXiv:quant-ph/9705052. [6] J. Preskill, Proc. R. Soc. A 454, 385 (1998)."
)
REFERENCES_WITH_TITLES = (
    "[8] G. Chen, S. Fulling, and M. Scully. Grover's algorithm for multiobject search in quantum computing. "
    "Physical Review A, 62:062303, 2000. [10] L. Grover. A fast quantum mechanical algorithm for database search. "
    "In Proceedings of the 28th Annual ACM Symposium on the Theory of Computing, pages 212-219, 1996."
)


def test_references_and_acknowledgements_are_junk():
    assert is_junk(REFERENCES)
    assert is_junk(REFERENCES_WITH_TITLES)
    assert is_junk(THANKS)
    assert is_junk(THANKS + " " + REFERENCES)
    assert is_junk("Acknowledgements I would like to thank everybody in the group. Special mention goes to Axel, who "
                   "always made me feel in good hands. The coffee machine also did a great job. It never stopped "
                   "working, not even during the long nights before a deadline, when nobody else was in the building.")


def test_real_content_is_kept():
    assert not is_junk(CONCLUSION)
    assert not is_junk(CONCLUSION + " " + THANKS + " " + REFERENCES)
    assert not is_junk("A short but normal chunk.")
    assert not is_junk("In 1935 Einstein, Podolsky and Rosen [1] questioned quantum mechanics, and Bell [2] found his "
                       "inequality in 1964. Since then many experiments have tested it. " + CONCLUSION)
    # "thanks to" is not an acknowledgement, and a table of contents only names the section
    assert not is_junk("Thanks to the symmetry of the state, the equation is simple. " + CONCLUSION)
    assert not is_junk("Concluding Remarks Acknowledgments References I. INTRODUCTION " + CONCLUSION)


def test_make_chunks_drops_junk_and_keeps_chunk_numbers():
    body = " ".join([CONCLUSION] * 4)
    paper = {
        "paper_id": "P", "title": "Title", "abstract": "Short abstract.", "text": "Title\n\nShort abstract.",
        "full_text": " ".join([body, REFERENCES, REFERENCES, REFERENCES, REFERENCES, REFERENCES]),
    }
    chunks = make_chunks(paper)
    assert [chunk["chunk_index"] for chunk in chunks] == list(range(len(chunks)))
    assert len(chunks) >= 2
    assert all(len(chunk["text"].split()) <= CHUNK_SIZE for chunk in chunks)
    assert not any(is_junk(chunk["text"]) for chunk in chunks)

    # A gap in the numbers shows where junk was dropped, so old citations still point to the same text
    paper["full_text"] = " ".join([REFERENCES] * 5 + [body])
    numbers = [chunk["chunk_index"] for chunk in make_chunks(paper)]
    assert numbers[0] == 0
    assert 1 not in numbers
    assert len(numbers) >= 2


def test_title_and_abstract_are_always_kept():
    paper = {"paper_id": "P", "title": "T", "abstract": REFERENCES, "text": "T\n\n" + REFERENCES, "full_text": ""}
    assert [chunk["chunk_id"] for chunk in make_chunks(paper)] == ["P#0"]


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
    print("All preprocessing tests passed!")
