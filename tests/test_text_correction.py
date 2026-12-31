import io
import json
import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'model'))
from text_correction import build_prompt, parse_output, model_directory
import text_correction


class TextCorrectionTests(unittest.TestCase):
    def test_direct_model_output_is_used_without_word_rules(self):
        model, tokenizer = MagicMock(), MagicMock()
        inputs = MagicMock()
        inputs.keys.return_value = ['input_ids']
        inputs.input_ids.shape = (1, 2)
        tokenizer.return_value = inputs
        tokenizer.decode.return_value = '{"corrected_text":"a model-selected phrase"}'
        directory = MagicMock()
        directory.__truediv__.return_value.exists.return_value = True
        events = [{'key': 'x', 'top': [{'key': 'x', 'prob': .9}]}]
        with patch.dict(text_correction.LOADED, {'windows': (model, tokenizer)}, clear=True), \
             patch.object(text_correction, 'model_directory', return_value=directory), \
             patch.dict(sys.modules, {'torch': SimpleNamespace(inference_mode=nullcontext)}):
            result = text_correction.correct_text('x', events, 'windows')
        self.assertEqual(result['corrected_text'], 'a model-selected phrase')
        messages = tokenizer.apply_chat_template.call_args.args[0]
        self.assertEqual(json.loads(messages[1]['content'])['events'], events)
        model.generate.assert_called_once()

    def test_ollama_profile_sends_evidence_and_parses_reply(self):
        events = [{'key': 'd', 'top': [{'key': 'd', 'prob': .6}]}]
        reply = MagicMock()
        reply.__enter__.return_value = io.BytesIO(json.dumps(
            {'message': {'content': '{"corrected_text":"machine"}'}}).encode())
        with patch.object(text_correction.urllib.request, 'urlopen', return_value=reply) as call:
            result = text_correction.correct_text('machind', events, 'windows-7b')
        self.assertEqual(result['corrected_text'], 'machine')
        sent = json.loads(call.call_args.args[0].data)
        self.assertEqual(json.loads(sent['messages'][1]['content'])['events'], events)

    @staticmethod
    def typed(text, unsure=()):
        names = {' ': 'space', '\n': 'enter', '<': 'backspace'}
        return [{'key': names.get(c, c), 'top': [{'key': names.get(c, c), 'prob': .5 if i in unsure else .99},
                                               {'key': 'e', 'prob': .005}, {'key': 's', 'prob': .001}]}
                for i, c in enumerate(text)]

    def test_key_prompt_lists_only_unsure_keys_after_backspace(self):
        typed = text_correction.typed_characters(self.typed('ab<machind ok', unsure={9}))
        question = text_correction.build_key_prompt(typed)[-1]['content']
        self.assertEqual(question, 'Text: amachind ok\nUnsure keys:\namachind: d 50% / e 0% / s 0%')

    def test_long_text_is_corrected_in_pieces_and_rewrites_are_rejected(self):
        replies = iter(['hello there', 'a completely different sentence', 'good bye'])
        with patch.object(text_correction, 'ollama_generate',
                          side_effect=lambda *_: json.dumps({'corrected_text': next(replies)})):
            result = text_correction.correct_text('hello thers\nxk7q2 mv\ngood bys',
                                                  self.typed('hello thers\nxk7q2 mv\ngood bys'), 'windows-7b')
        self.assertEqual(result['corrected_text'], 'hello there\nxk7q2 mv\ngood bye')

    def test_ollama_unavailable_is_reported_as_missing(self):
        with patch.object(text_correction.urllib.request, 'urlopen', side_effect=OSError('refused')):
            with self.assertRaises(FileNotFoundError):
                text_correction.correct_text('x', [], 'windows-7b')

    def test_evidence_is_preserved_as_data(self):
        events = [{'key': 'd', 'top': [{'key': 'd', 'prob': .6}, {'key': 'e', 'prob': .3}]}]
        prompt = build_prompt('machind', events)
        data = json.loads(prompt[1]['content'])
        self.assertEqual(data['events'], events)
        self.assertEqual(data['original_text'], 'machind')
        self.assertNotIn('reference', data)

    def test_reasoning_and_fences(self):
        self.assertEqual(parse_output('<think></think>```json\n{"corrected_text":"machine learning"}\n```'), 'machine learning')

    def test_invalid_output_is_not_a_correction(self):
        for value in ['hello', '{"corrected_text":123}', '{"corrected_text":null}']:
            with self.assertRaises(ValueError):
                parse_output(value)

    def test_profile_cannot_escape_cache(self):
        with self.assertRaises(ValueError):
            model_directory('../secret')
