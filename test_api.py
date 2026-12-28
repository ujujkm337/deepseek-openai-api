"""Тесты DeepSeek Local OpenAI API (mock-ответы DeepSeek, без браузера и без сети).

Запуск:
    python test_api.py
    pytest test_api.py -q        # если установлен pytest

Покрытие:
  * DSML в полноширинном виде (<｜DSML｜calls>) и с пробелами (< | | DSML | | calls>)
  * JSON-форматы: <<<TOOL_CALL>>>, <ds_tool_call>, <tool_call>, <function_call>
  * XML-теги <run_command>, <read_file>, <list_dir>
  * messages_to_prompt с tools / tool_choice / role="tool" / assistant.tool_calls
  * StreamGuard: отсутствие утечки служебных тегов в SSE
  * POST /v1/chat/completions при stream=false и stream=true
"""
from __future__ import annotations

import asyncio
import io
import json
import os
import unittest
from contextlib import redirect_stdout

os.environ.setdefault("HEADLESS", "1")  # тесты никогда не открывают браузер

import app as api  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


def _sse_chunks(body: str) -> list[str]:
    """Возвращает полезную нагрузку всех data-строк SSE-ответа."""
    out = []
    for line in body.splitlines():
        if line.startswith("data: "):
            out.append(line[len("data: "):].strip())
    return out


def _tool_json_stream(body: str) -> list[dict]:
    return [json.loads(c) for c in _sse_chunks(body) if c.startswith("{")]


def _assemble_content(chunks: list[dict]) -> str:
    text = ""
    for chunk in chunks:
        for choice in chunk.get("choices", []):
            delta = choice.get("delta") or {}
            if delta.get("content"):
                text += delta["content"]
    return text


# ---------------------------------------------------------------------------
# 1. Парсер вызовов инструментов
# ---------------------------------------------------------------------------
class ParseToolCallsTest(unittest.TestCase):
    def assert_one_call(self, calls, name, args):
        self.assertEqual(len(calls), 1, f"ожидался 1 вызов, получено: {calls}")
        call = calls[0]
        self.assertEqual(call["type"], "function")
        self.assertEqual(call["function"]["name"], name)
        self.assertRegex(call["id"], r"^call_\d+_\d+$")
        parsed = json.loads(call["function"]["arguments"])
        self.assertEqual(parsed, args)
        self.assertIsInstance(call["function"]["arguments"], str)

    # --- <<<TOOL_CALL>>> ---------------------------------------------------
    def test_single_tool_call_block(self):
        raw = '<<<TOOL_CALL>>>{"name":"read_file","arguments":{"path":"app.py"}}<<<END_TOOL_CALL>>>'
        clean, calls = api.parse_tool_calls(raw)
        self.assertEqual(clean, "")
        self.assert_one_call(calls, "read_file", {"path": "app.py"})

    def test_tool_call_block_with_prose(self):
        raw = (
            "Сейчас посмотрю файл.\n\n"
            '<<<TOOL_CALL>>>{"name":"read_file","arguments":{"path":"README.md"}}<<<END_TOOL_CALL>>>'
        )
        clean, calls = api.parse_tool_calls(raw)
        self.assertEqual(clean, "Сейчас посмотрю файл.")
        self.assert_one_call(calls, "read_file", {"path": "README.md"})

    def test_tool_call_array(self):
        raw = (
            '<<<TOOL_CALL>>>[{"name":"read_file","arguments":{"path":"a.py"}},'
            '{"name":"list_dir","arguments":{"path":"."}}]<<<END_TOOL_CALL>>>'
        )
        _, calls = api.parse_tool_calls(raw)
        self.assertEqual([c["function"]["name"] for c in calls], ["read_file", "list_dir"])
        self.assertEqual([json.loads(c["function"]["arguments"]) for c in calls], [{"path": "a.py"}, {"path": "."}])
        self.assertEqual(len({c["id"] for c in calls}), 2)

    def test_tool_call_block_without_closing_tag(self):
        raw = '<<<TOOL_CALL>>>{"name":"list_dir","arguments":{"path":"src"}}'
        clean, calls = api.parse_tool_calls(raw)
        self.assertEqual(clean, "")
        self.assert_one_call(calls, "list_dir", {"path": "src"})

    def test_malformed_tool_call_block_is_removed_without_crash(self):
        raw = "Начинаю.\n<<<TOOL_CALL>>>{oops<<<END_TOOL_CALL>>>"
        clean, calls = api.parse_tool_calls(raw)
        self.assertEqual(calls, [])
        self.assertEqual(clean, "Начинаю.")
        self.assertNotIn("<<<TOOL_CALL", clean)

    # --- DSML -------------------------------------------------------------
    def test_dsml_fullwidth(self):
        raw = (
            "Сейчас прочитаю файл.\n"
            "<｜DSML｜calls>\n"
            '<｜DSML｜invoke name="read_file">\n'
            '<｜DSML｜parameter name="path" string="false">src/app.py</｜DSML｜parameter>\n'
            '<｜DSML｜parameter name="limit" string="false">40</｜DSML｜parameter>\n'
            "</｜DSML｜invoke>\n"
            "</｜DSML｜calls>"
        )
        clean, calls = api.parse_tool_calls(raw)
        self.assertEqual(clean, "Сейчас прочитаю файл.")
        self.assert_one_call(calls, "read_file", {"path": "src/app.py", "limit": 40})

    def test_dsml_spaced_with_entities_and_types(self):
        raw = (
            "< | | DSML | | calls>\n"
            '< | | DSML | | invoke name="run_command">\n'
            '< | | DSML | | parameter name="command">echo &quot;a &amp;&amp; b&quot; | cat'
            "</ | | DSML | | parameter>\n"
            '< | | DSML | | parameter name="timeout" string="false">30</ | | DSML | | parameter>\n'
            '< | | DSML | | parameter name="background" string="false">true</ | | DSML | | parameter>\n'
            '< | | DSML | | parameter name="flags" string="false">["--json", "--yes"]</ | | DSML | | parameter>\n'
            "</ | | DSML | | invoke>\n"
            "</ | | DSML | | calls>"
        )
        clean, calls = api.parse_tool_calls(raw)
        self.assertEqual(clean, "")
        self.assert_one_call(
            calls,
            "run_command",
            {
                "command": 'echo "a && b" | cat',
                "timeout": 30,
                "background": True,
                "flags": ["--json", "--yes"],
            },
        )

    def test_dsml_multiple_invokes(self):
        raw = (
            "<｜DSML｜calls>"
            '<｜DSML｜invoke name="read_file"><｜DSML｜parameter name="path">a.py</｜DSML｜parameter></｜DSML｜invoke>'
            '<｜DSML｜invoke name="read_file"><｜DSML｜parameter name="path">b.py</｜DSML｜parameter></｜DSML｜invoke>'
            "</｜DSML｜calls>"
        )
        clean, calls = api.parse_tool_calls(raw)
        self.assertEqual(clean, "")
        self.assertEqual([c["function"]["name"] for c in calls], ["read_file", "read_file"])
        self.assertEqual(
            [json.loads(c["function"]["arguments"]) for c in calls],
            [{"path": "a.py"}, {"path": "b.py"}],
        )
        self.assertEqual(len({c["id"] for c in calls}), 2)

    def test_dsml_invoke_without_container(self):
        raw = (
            'Готово. <｜DSML｜invoke name="list_dir"><｜DSML｜parameter name="path" string="false">.</｜DSML｜parameter>'
            "</｜DSML｜invoke>"
        )
        clean, calls = api.parse_tool_calls(raw)
        self.assertEqual(clean, "Готово.")
        self.assert_one_call(calls, "list_dir", {"path": "."})

    def test_dsml_parameter_value_with_less_than(self):
        raw = (
            "<｜DSML｜invoke name=\"write_file\">"
            '<｜DSML｜parameter name="content" string="true">if (a &lt; b &amp;&amp; c &gt; d) {{x}}'
            "</｜DSML｜parameter></｜DSML｜invoke>"
        )
        _, calls = api.parse_tool_calls(raw)
        self.assert_one_call(calls, "write_file", {"content": "if (a < b && c > d) {{x}}"})

    # --- JSON-теги --------------------------------------------------------
    def test_ds_tool_call_tag(self):
        raw = 'Пишу файл. <ds_tool_call>{"name":"write_file","arguments":{"path":"a.txt","content":"hi"}}</ds_tool_call>'
        clean, calls = api.parse_tool_calls(raw)
        self.assertEqual(clean, "Пишу файл.")
        self.assert_one_call(calls, "write_file", {"path": "a.txt", "content": "hi"})

    def test_tool_call_tag(self):
        raw = '<tool_call>{"name":"list_dir","arguments":{"path":"."}}</tool_call>'
        clean, calls = api.parse_tool_calls(raw)
        self.assertEqual(clean, "")
        self.assert_one_call(calls, "list_dir", {"path": "."})

    def test_function_call_tag_with_json_string_arguments(self):
        raw = '<function_call>{"name":"search_files","arguments":"{\\"query\\":\\"parser\\"}"}</function_call>'
        _, calls = api.parse_tool_calls(raw)
        self.assert_one_call(calls, "search_files", {"query": "parser"})

    def test_tool_call_tag_with_wrapped_function_object(self):
        raw = (
            "<tool_call>"
            '{"type":"function","function":{"name":"read_file","arguments":{"path":"app.py"}}}'
            "</tool_call>"
        )
        _, calls = api.parse_tool_calls(raw)
        self.assert_one_call(calls, "read_file", {"path": "app.py"})

    # --- XML-теги ---------------------------------------------------------
    def test_xml_run_command(self):
        raw = "Запускаю проверку.\n<run_command>command: ls -la</run_command>"
        clean, calls = api.parse_tool_calls(raw)
        self.assertEqual(clean, "Запускаю проверку.")
        self.assert_one_call(calls, "run_command", {"command": "ls -la"})

    def test_xml_read_file_and_list_dir(self):
        raw = "<read_file>path: app.py</read_file>\n<list_dir>path: .</list_dir>"
        clean, calls = api.parse_tool_calls(raw)
        self.assertEqual(clean, "")
        self.assertEqual([c["function"]["name"] for c in calls], ["read_file", "list_dir"])
        self.assertEqual([json.loads(c["function"]["arguments"]) for c in calls], [{"path": "app.py"}, {"path": "."}])

    def test_xml_run_command_without_key(self):
        raw = "<run_command>pytest -q</run_command>"
        _, calls = api.parse_tool_calls(raw)
        self.assert_one_call(calls, "run_command", {"command": "pytest -q"})

    def test_xml_with_entity_and_numeric_coercion(self):
        raw = "<run_command>command: cat a.txt &amp;&amp; head -1 b.txt\ntimeout: 15</run_command>"
        _, calls = api.parse_tool_calls(raw)
        self.assert_one_call(
            calls, "run_command", {"command": "cat a.txt && head -1 b.txt", "timeout": 15}
        )

    # --- общее ------------------------------------------------------------
    def test_plain_text_is_untouched(self):
        raw = "Вот пример кода:\n\n```python\nprint('hello <world>')\n```\n\nГотово."
        clean, calls = api.parse_tool_calls(raw)
        self.assertEqual(calls, [])
        self.assertIn("print('hello <world>')", clean)
        self.assertTrue(clean.startswith("Вот пример кода:"))

    def test_mixed_formats_in_one_message(self):
        raw = (
            "Делаю два шага.\n"
            '<<<TOOL_CALL>>>{"name":"read_file","arguments":{"path":"a.py"}}<<<END_TOOL_CALL>>>\n'
            "<｜DSML｜invoke name=\"list_dir\"><｜DSML｜parameter name=\"path\">.</｜DSML｜parameter></｜DSML｜invoke>\n"
            "<run_command>command: echo ok</run_command>"
        )
        clean, calls = api.parse_tool_calls(raw)
        self.assertEqual(clean, "Делаю два шага.")
        self.assertEqual(
            [c["function"]["name"] for c in calls], ["read_file", "list_dir", "run_command"]
        )

    def test_invalid_arguments_string_becomes_valid_json(self):
        raw = '<<<TOOL_CALL>>>{"name":"run_command","arguments":"ls -la"}<<<END_TOOL_CALL>>>'
        _, calls = api.parse_tool_calls(raw)
        self.assert_one_call(calls, "run_command", {"input": "ls -la"})

    def test_arguments_always_valid_json(self):
        raw = (
            "<<<TOOL_CALL>>>{\"name\":\"a\",\"arguments\":{\"x\":1}}<<<END_TOOL_CALL>>>"
            "<ds_tool_call>{\"name\":\"b\"}</ds_tool_call>"
        )
        _, calls = api.parse_tool_calls(raw)
        self.assertEqual(len(calls), 2)
        for call in calls:
            json.loads(call["function"]["arguments"])  # не должно бросать

    def test_dsml_inside_tool_call_block_is_not_duplicated(self):
        raw = (
            "<<<TOOL_CALL>>>"
            '<｜DSML｜invoke name="read_file"><｜DSML｜parameter name="path">a.py</｜DSML｜parameter></｜DSML｜invoke>'
            "<<<END_TOOL_CALL>>>"
        )
        clean, calls = api.parse_tool_calls(raw)
        self.assertEqual(clean, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"path": "a.py"})

    # --- неэкранированные кавычки внутри значений -------------------------
    def test_unescaped_quotes_in_bash_command_from_report(self):
        raw = '<<<TOOL_CALL>>>{"name":"bash","arguments":{"command":""hi" | Set-Content -Path example.txt -Encoding utf8","description":"Creates example.txt with content"}}<<<END_TOOL_CALL>>>'
        clean, calls = api.parse_tool_calls(raw)
        self.assertEqual(clean, "")
        self.assert_one_call(
            calls,
            "bash",
            {
                "command": '"hi" | Set-Content -Path example.txt -Encoding utf8',
                "description": "Creates example.txt with content",
            },
        )

    def test_unescaped_quotes_and_newlines_in_patch(self):
        raw = (
            '<<<TOOL_CALL>>>{"name":"patch","arguments":{"path":"a.py",'
            '"patch":"*** Begin Patch\n@@\n-print("old")\n+print("new", {"x": 1})\n*** End Patch"}}'
            "<<<END_TOOL_CALL>>>"
        )
        clean, calls = api.parse_tool_calls(raw)
        self.assertEqual(clean, "")
        self.assert_one_call(
            calls,
            "patch",
            {
                "path": "a.py",
                "patch": '*** Begin Patch\n@@\n-print("old")\n+print("new", {"x": 1})\n*** End Patch',
            },
        )


# ---------------------------------------------------------------------------
# 2. StreamGuard — защита SSE от утечки служебных тегов
# ---------------------------------------------------------------------------
class StreamGuardTest(unittest.TestCase):
    def _drive(self, snapshots):
        guard = api.StreamGuard()
        return "".join(guard.feed(snapshot) for snapshot in snapshots), guard

    def test_plain_text_streams_as_deltas(self):
        text, guard = self._drive(["При", "Привет", "Привет, мир!"])
        self.assertEqual(text, "Привет, мир!")
        self.assertFalse(guard.suppressed)

    def test_tool_call_marker_stops_stream(self):
        snapshots = [
            "Сейчас прочитаю файл.\n",
            "Сейчас прочитаю файл.\n<<<",
            "Сейчас прочитаю файл.\n<<<TOOL_CALL>>>{\"name\":\"read_file\",",
            "Сейчас прочитаю файл.\n<<<TOOL_CALL>>>{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.py\"}}<<<END_TOOL_CALL>>>",
        ]
        text, guard = self._drive(snapshots)
        self.assertEqual(text, "Сейчас прочитаю файл.\n")
        self.assertTrue(guard.suppressed)
        self.assertNotIn("<<<", text)
        self.assertNotIn("TOOL_CALL", text)

    def test_spaced_dsml_marker_stops_stream(self):
        snapshots = [
            "Готово. ",
            "Готово. < | | DS",
            "Готово. < | | DSML | | calls>\n< | | DSML | | invoke name=\"read_file\">",
        ]
        text, guard = self._drive(snapshots)
        self.assertEqual(text, "Готово. ")
        self.assertTrue(guard.suppressed)
        self.assertNotIn("DS", text)

    def test_fullwidth_dsml_marker_stops_stream(self):
        snapshots = ["Ответ:", "Ответ:\n<｜DSM", "Ответ:\n<｜DSML｜calls><｜DSML｜invoke name=\"list_dir\">"]
        text, guard = self._drive(snapshots)
        self.assertEqual(text, "Ответ:\n")
        self.assertTrue(guard.suppressed)

    def test_ds_tool_call_marker_stops_stream(self):
        text, guard = self._drive(["Ищу.", "Ищу.<ds_tool", "Ищу.<ds_tool_call>{\"name\":\"list_dir\"}</ds_tool_call>"])
        self.assertEqual(text, "Ищу.")
        self.assertTrue(guard.suppressed)

    def test_stream_after_suppression_is_silent(self):
        guard = api.StreamGuard()
        self.assertEqual(guard.feed("Текст <tool_call>{}"), "Текст ")
        self.assertEqual(guard.feed("Текст <tool_call>{} и ещё"), "")

    def test_dom_repaint_does_not_duplicate_text(self):
        guard = api.StreamGuard()
        first = guard.feed("Привет")
        second = guard.feed("Привет, мир")
        third = guard.feed("Привет, мир!")  # тот же префикс — только новая дельта
        self.assertEqual(first + second + third, "Привет, мир!")


# ---------------------------------------------------------------------------
# 3. messages_to_prompt
# ---------------------------------------------------------------------------
class MessagesToPromptTest(unittest.TestCase):
    def test_single_user_message_is_unchanged(self):
        self.assertEqual(api.messages_to_prompt([{"role": "user", "content": "Привет"}]), "Привет")

    def test_content_parts_are_flattened(self):
        prompt = api.messages_to_prompt(
            [{"role": "user", "content": [{"type": "text", "text": "строка 1"}, {"type": "text", "text": "строка 2"}]}]
        )
        self.assertIn("строка 1", prompt)
        self.assertIn("строка 2", prompt)

    def test_tools_instruction_is_compact_and_contains_schema(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file from disk",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            }
        ]
        prompt = api.messages_to_prompt([{"role": "user", "content": "прочитай app.py"}], tools=tools)
        self.assertIn("<<<TOOL_CALL>>>", prompt)
        self.assertIn("<<<END_TOOL_CALL>>>", prompt)
        self.assertIn("read_file", prompt)
        self.assertIn("Read a file from disk", prompt)
        self.assertIn('"path"', prompt)
        self.assertIn("прочитай app.py", prompt)

    def test_tool_choice_required_and_forced(self):
        tools = [{"type": "function", "function": {"name": "read_file", "parameters": {}}}]
        required = api.messages_to_prompt([{"role": "user", "content": "x"}], tools=tools, tool_choice="required")
        self.assertIn("MUST call at least one tool", required)
        forced = api.messages_to_prompt(
            [{"role": "user", "content": "x"}],
            tools=tools,
            tool_choice={"type": "function", "function": {"name": "read_file"}},
        )
        self.assertIn('You MUST call the tool "read_file"', forced)
        none = api.messages_to_prompt([{"role": "user", "content": "x"}], tools=tools, tool_choice="none")
        self.assertNotIn("read_file", none)
        self.assertIn("disabled", none)

    def test_tool_role_and_assistant_tool_calls_are_serialized(self):
        messages = [
            {"role": "system", "content": "Ты помощник."},
            {"role": "user", "content": "прочитай app.py"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path":"app.py"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "name": "read_file", "content": "print('hi')"},
            {"role": "user", "content": "что там?"},
        ]
        prompt = api.messages_to_prompt(messages)
        self.assertIn("[SYSTEM]\nТы помощник.", prompt)
        self.assertIn("[USER]\nпрочитай app.py", prompt)
        self.assertIn('[ASSISTANT]\n<<<TOOL_CALL>>>{"name":"read_file","arguments":{"path":"app.py"}}<<<END_TOOL_CALL>>>', prompt)
        self.assertIn("[TOOL RESULT name=read_file id=call_1]\nprint('hi')", prompt)
        self.assertIn("[USER]\nчто там?", prompt)
        self.assertLess(prompt.index("[ASSISTANT]"), prompt.index("[TOOL RESULT"))

    def test_system_only_plus_tools(self):
        prompt = api.messages_to_prompt(
            [{"role": "system", "content": "Правила"}, {"role": "user", "content": "Вопрос"}],
            tools=[{"type": "function", "function": {"name": "grep", "parameters": {"type": "object"}}}],
        )
        self.assertTrue(prompt.startswith("[TOOL CALLING]"))
        self.assertIn("[SYSTEM]\nПравила", prompt)

    def test_empty_messages(self):
        self.assertEqual(api.messages_to_prompt([]), "")


# ---------------------------------------------------------------------------
# 4. Дельта-отправка в живое окно (без повторной отправки истории и схем)
# ---------------------------------------------------------------------------
class DeltaSendTest(unittest.TestCase):
    def setUp(self):
        self._orig_primed = api._PRIMED_COUNT
        self._orig_delta = api.DELTA_SEND
        self._orig_reminder = api.DELTA_TOOLS_REMINDER
        api._reset_conversation()
        api.DELTA_SEND = True
        api.DELTA_TOOLS_REMINDER = True
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file from disk",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            }
        ]
        self.first_messages = [
            {"role": "system", "content": "Ты помощник."},
            {"role": "user", "content": "прочитай app.py"},
        ]
        self.second_messages = self.first_messages + [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path":"app.py"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "name": "read_file", "content": "print('hi')"},
        ]

    def tearDown(self):
        api.DELTA_SEND = self._orig_delta
        api.DELTA_TOOLS_REMINDER = self._orig_reminder
        api._PRIMED_COUNT = self._orig_primed

    def test_first_step_sends_full_prime_and_marks_primed(self):
        prompt, is_full = api._prepare_window_prompt(self.first_messages, self.tools, "auto")
        self.assertTrue(is_full)
        self.assertIn("[TOOL CALLING]", prompt)
        self.assertIn("[SYSTEM]\nТы помощник.", prompt)
        self.assertIn("прочитай app.py", prompt)
        self.assertIn("Read a file from disk", prompt)
        self.assertEqual(api._PRIMED_COUNT, 2)

    def test_second_step_sends_only_new_tool_result(self):
        api._prepare_window_prompt(self.first_messages, self.tools, "auto")
        prompt, is_full = api._prepare_window_prompt(self.second_messages, self.tools, "auto")
        self.assertFalse(is_full)
        self.assertIn("[TOOL RESULT name=read_file id=call_1]\nprint('hi')", prompt)
        self.assertIn("Продолжай работу", prompt)
        self.assertNotIn("[SYSTEM]", prompt)
        self.assertNotIn("прочитай app.py", prompt)
        self.assertNotIn("Read a file from disk", prompt)
        self.assertEqual(api._PRIMED_COUNT, 4)

    def test_same_length_retry_is_full_prime(self):
        api._prepare_window_prompt(self.first_messages, self.tools, "auto")
        prompt, is_full = api._prepare_window_prompt(self.first_messages, self.tools, "auto")
        self.assertTrue(is_full)
        self.assertIn("[SYSTEM]\nТы помощник.", prompt)
        self.assertEqual(api._PRIMED_COUNT, 2)

    def test_delta_disabled_always_full_prime(self):
        api.DELTA_SEND = False
        api._prepare_window_prompt(self.first_messages, self.tools, "auto")
        prompt, is_full = api._prepare_window_prompt(self.second_messages, self.tools, "auto")
        self.assertTrue(is_full)
        self.assertIn("[SYSTEM]\nТы помощник.", prompt)
        self.assertIn("Read a file from disk", prompt)
        self.assertIn("[TOOL RESULT name=read_file id=call_1]\nprint('hi')", prompt)
        self.assertEqual(api._PRIMED_COUNT, 4)

    def test_reset_forces_full_prime_again(self):
        api._prepare_window_prompt(self.first_messages, self.tools, "auto")
        api._reset_conversation()
        prompt, is_full = api._prepare_window_prompt(self.second_messages, self.tools, "auto")
        self.assertTrue(is_full)
        self.assertIn("[SYSTEM]\nТы помощник.", prompt)
        self.assertIn("Read a file from disk", prompt)
        self.assertEqual(api._PRIMED_COUNT, 4)

    def test_log_tool_results_respects_since_and_truncates(self):
        messages = [
            {"role": "user", "content": "x"},
            {"role": "tool", "tool_call_id": "call_1", "name": "read_file", "content": "ok"},
            {"role": "tool", "tool_call_id": "call_2", "name": "bash", "content": "x" * 120},
        ]
        buf = io.StringIO()
        with redirect_stdout(buf):
            count = api._log_tool_results(messages, since=1)
        out = buf.getvalue()
        self.assertEqual(count, 2)
        self.assertIn("TOOL RESULT read_file id=call_1: ok", out)
        self.assertIn("TOOL RESULT bash id=call_2: " + "x" * 80 + "…", out)
        self.assertNotIn("x" * 81, out)


# ---------------------------------------------------------------------------
# 5. Выбор провайдера: DeepSeek или Qwen
# ---------------------------------------------------------------------------
class ProviderConfigTest(unittest.TestCase):
    def test_qwen_provider_config(self):
        cfg = api._provider_config("Qwen")
        self.assertEqual(cfg["name"], "qwen")
        self.assertEqual(cfg["label"], "Qwen")
        self.assertEqual(cfg["url"], "https://chat.qwen.ai")
        self.assertEqual(cfg["model"], "qwen-web")
        self.assertIn("qwen-web", cfg["model_aliases"])
        self.assertEqual(cfg["input_selector"], "textarea.message-input-textarea")
        self.assertEqual(cfg["answer_count_selector"], ".chat-response-message")
        self.assertIn("button.send-button", cfg["send_button_selectors"])
        self.assertEqual(cfg["profile_dir_name"], "browser_profile_qwen")

    def test_deepseek_provider_config_and_unknown_fallback(self):
        cfg = api._provider_config("deepseek")
        self.assertEqual(cfg["name"], "deepseek")
        self.assertEqual(cfg["label"], "DeepSeek")
        self.assertEqual(cfg["url"], "https://chat.deepseek.com")
        self.assertEqual(cfg["model"], "deepseek-web")
        self.assertEqual(cfg["input_selector"], "textarea")
        self.assertEqual(cfg["answer_count_selector"], ".ds-markdown")
        self.assertEqual(cfg["send_button_selectors"], ())
        self.assertEqual(api._provider_config("unknown")["name"], "deepseek")
        self.assertEqual(api._provider_config(None)["name"], "deepseek")

    def test_answer_js_supports_both_providers(self):
        self.assertIn(".ds-markdown", api._READ_ANSWER_JS)
        self.assertIn(".chat-response-message", api._READ_ANSWER_JS)
        self.assertIn(".qwen-markdown", api._READ_ANSWER_JS)
        self.assertIn("pickMarkdown", api._READ_ANSWER_JS)
        self.assertIn("list-item", api._READ_ANSWER_JS)
        self.assertIn("pendingListPrefix", api._READ_ANSWER_JS)
        self.assertIn("getComputedStyle", api._READ_ANSWER_JS)
        self.assertIn(".chat-response-message", api._COUNT_ANSWERS_JS)
        self.assertIn(".qwen-markdown", api._COUNT_ANSWERS_JS)
        self.assertIn("войти", api._LOGIN_BUTTON_JS)

    def _fake_page_for_submit(self):
        state = {"clicked": False, "pressed": []}

        class _FakeFirst:
            async def click(self, **kwargs):  # noqa: ARG002
                state["clicked"] = True

        class _FakeLocator:
            def __init__(self):
                self.first = _FakeFirst()

            async def count(self):
                return 1

        class _FakeKeyboard:
            async def press(self, key):
                state["pressed"].append(key)

        class _FakePage:
            def __init__(self):
                self.keyboard = _FakeKeyboard()

            def locator(self, selector):  # noqa: ARG002
                return _FakeLocator()

        return _FakePage(), state

    def test_submit_prompt_clicks_send_button_when_configured(self):
        page, state = self._fake_page_for_submit()
        original = api.SEND_BUTTON_SELECTORS
        api.SEND_BUTTON_SELECTORS = ("button.send-button",)
        try:
            asyncio.run(api._submit_prompt(page))
        finally:
            api.SEND_BUTTON_SELECTORS = original
        self.assertTrue(state["clicked"])
        self.assertEqual(state["pressed"], [])

    def test_submit_prompt_falls_back_to_enter_without_send_selectors(self):
        page, state = self._fake_page_for_submit()
        original = api.SEND_BUTTON_SELECTORS
        api.SEND_BUTTON_SELECTORS = ()
        try:
            asyncio.run(api._submit_prompt(page))
        finally:
            api.SEND_BUTTON_SELECTORS = original
        self.assertFalse(state["clicked"])
        self.assertEqual(state["pressed"], ["Enter"])

    def test_access_verification_detection(self):
        self.assertIn("access verification", api._ACCESS_VERIFICATION_JS)

        class _FakePage:
            def __init__(self, value):
                self._value = value

            async def evaluate(self, _js):
                return self._value

        self.assertTrue(asyncio.run(api._access_verification_visible(_FakePage(True))))
        self.assertFalse(asyncio.run(api._access_verification_visible(_FakePage(False))))


# ---------------------------------------------------------------------------
# 6. Управление мышью (computer_use.py)
# ---------------------------------------------------------------------------
class ComputerUseTest(unittest.TestCase):
    def _prompt_with_computer_use(self, enabled: bool) -> str:
        original = api.COMPUTER_USE
        api.COMPUTER_USE = enabled
        try:
            return api.messages_to_prompt(
                [{"role": "user", "content": "покликай мышкой"}],
                tools=[{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}],
            )
        finally:
            api.COMPUTER_USE = original

    def test_prompt_includes_computer_use_when_enabled(self):
        prompt = self._prompt_with_computer_use(True)
        self.assertIn("[COMPUTER USE]", prompt)
        self.assertIn("computer_use.py", prompt)
        self.assertIn("COMPUTER_USE_ALLOW", prompt)

    def test_prompt_omits_computer_use_when_disabled(self):
        prompt = self._prompt_with_computer_use(False)
        self.assertNotIn("[COMPUTER USE]", prompt)

    def test_helper_refuses_mutating_action_without_allow(self):
        import computer_use
        from contextlib import redirect_stderr

        original = os.environ.pop("COMPUTER_USE_ALLOW", None)
        buf = io.StringIO()
        try:
            with redirect_stderr(buf):
                code = computer_use.main(["move", "10", "10"])
        finally:
            if original is not None:
                os.environ["COMPUTER_USE_ALLOW"] = original
        self.assertEqual(code, 2)
        self.assertIn("COMPUTER_USE_ALLOW", buf.getvalue())

    def test_helper_parser_click(self):
        import computer_use

        args = computer_use.build_parser().parse_args(
            ["click", "1", "2", "--clicks", "2", "--button", "right"]
        )
        self.assertEqual((args.action, args.x, args.y, args.clicks, args.button), ("click", 1, 2, 2, "right"))


# ---------------------------------------------------------------------------
# 7. HTTP-интеграция (веб-чат замокан)
# ---------------------------------------------------------------------------
class _FakeLocator:
    def __init__(self, count: int) -> None:
        self._count = count

    async def count(self) -> int:
        return self._count


class _FakePage:
    def __init__(self) -> None:
        self.goto_calls: list[str] = []

    async def goto(self, url: str, **kwargs) -> None:  # noqa: ARG002
        self.goto_calls.append(url)

    def locator(self, selector: str) -> _FakeLocator:  # noqa: ARG002
        return _FakeLocator(1)

    def is_closed(self) -> bool:
        return False


class ChatCompletionsHttpTest(unittest.TestCase):
    def setUp(self):
        self._orig_ready = api._ensure_ready
        self._orig_collect = api._collect_via_live_page
        self._orig_ensure_page = api._ensure_page
        self._orig_api_key = api.API_KEY
        self._orig_primed = api._PRIMED_COUNT
        self._orig_delta = api.DELTA_SEND
        self._orig_reminder = api.DELTA_TOOLS_REMINDER

        async def _ready() -> None:
            return None

        api._ensure_ready = _ready
        api.API_KEY = ""
        api.DELTA_SEND = True
        api.DELTA_TOOLS_REMINDER = True
        api._reset_conversation()
        self.client = TestClient(api.app)

    def tearDown(self):
        api._ensure_ready = self._orig_ready
        api._collect_via_live_page = self._orig_collect
        api._ensure_page = self._orig_ensure_page
        api.API_KEY = self._orig_api_key
        api.DELTA_SEND = self._orig_delta
        api.DELTA_TOOLS_REMINDER = self._orig_reminder
        api._PRIMED_COUNT = self._orig_primed

    def _mock_deepseek(self, snapshots: list[str], final: str | None = None) -> None:
        """Мок _collect_via_live_page: отдаёт снапшоты текста, как это делает окно DeepSeek."""

        async def _collect(prompt: str, on_snapshot=None) -> str:  # noqa: ARG001
            for snapshot in snapshots:
                if on_snapshot is not None:
                    on_snapshot(snapshot)
                await asyncio.sleep(0)
            return final if final is not None else (snapshots[-1] if snapshots else "")

        api._collect_via_live_page = _collect

    # --- non-stream -------------------------------------------------------
    def test_non_stream_plain_text(self):
        self._mock_deepseek(["Готово, вот ответ."])
        response = self.client.post(
            "/v1/chat/completions",
            json={"model": "deepseek-web", "messages": [{"role": "user", "content": "привет"}]},
        )
        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        self.assertEqual(payload["object"], "chat.completion")
        choice = payload["choices"][0]
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertEqual(choice["message"]["content"], "Готово, вот ответ.")
        self.assertNotIn("tool_calls", choice["message"])
        self.assertEqual(payload["usage"]["total_tokens"] > 0, True)

    def test_non_stream_dsml_tool_call(self):
        raw = (
            "Сейчас прочитаю файл.\n"
            "< | | DSML | | calls>\n"
            '< | | DSML | | invoke name="read_file">\n'
            '< | | DSML | | parameter name="path" string="false">app.py</ | | DSML | | parameter>\n'
            "</ | | DSML | | invoke>\n"
            "</ | | DSML | | calls>"
        )
        self._mock_deepseek([raw])
        response = self.client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "прочитай app.py"}],
                "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}],
                "tool_choice": "auto",
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        choice = payload["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(choice["message"]["content"], "Сейчас прочитаю файл.")
        self.assertNotIn("DSML", json.dumps(payload, ensure_ascii=False))
        calls = choice["message"]["tool_calls"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "read_file")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"path": "app.py"})

    def test_non_stream_tool_block_is_not_leaked(self):
        raw = '<<<TOOL_CALL>>>{"name":"list_dir","arguments":{"path":"."}}<<<END_TOOL_CALL>>>'
        self._mock_deepseek([raw])
        response = self.client.post(
            "/v1/chat/completions", json={"messages": [{"role": "user", "content": "список файлов"}]}
        )
        payload = response.json()
        self.assertEqual(payload["choices"][0]["finish_reason"], "tool_calls")
        self.assertIsNone(payload["choices"][0]["message"]["content"])
        self.assertNotIn("TOOL_CALL", response.text)

    def test_non_stream_empty_messages_returns_400(self):
        response = self.client.post("/v1/chat/completions", json={"messages": []})
        self.assertEqual(response.status_code, 400)

    def test_non_stream_broken_json_returns_400(self):
        response = self.client.post(
            "/v1/chat/completions", content=b"{not json", headers={"content-type": "application/json"}
        )
        self.assertEqual(response.status_code, 400)

    def test_non_stream_ui_error_returns_503(self):
        async def _broken(prompt: str, on_snapshot=None) -> str:  # noqa: ARG001
            raise api.DeepSeekUIError("Окно браузера закрыто")

        api._collect_via_live_page = _broken
        response = self.client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "x"}]})
        self.assertEqual(response.status_code, 503)
        self.assertIn("Окно браузера закрыто", response.json()["error"]["message"])

    def test_failed_send_resets_delta_state(self):
        async def _broken(prompt: str, on_snapshot=None) -> str:  # noqa: ARG001
            raise api.DeepSeekUIError("Окно браузера закрыто")

        api._collect_via_live_page = _broken
        response = self.client.post(
            "/v1/chat/completions", json={"messages": [{"role": "user", "content": "привет"}]}
        )
        self.assertEqual(response.status_code, 503)
        self.assertEqual(api._PRIMED_COUNT, 0)
        self.assertEqual(api._PRIMED_URL, "")

    def test_not_ready_returns_503(self):
        async def _not_ready() -> None:
            raise api.DeepSeekUIError("На chat.deepseek.com не найдено поле ввода")

        api._ensure_ready = _not_ready
        response = self.client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "x"}]})
        self.assertEqual(response.status_code, 503)
        self.assertIn("поле ввода", response.json()["error"]["message"])

    def test_delta_second_step_sends_only_tool_result(self):
        prompts: list[str] = []

        async def _collect(prompt: str, on_snapshot=None) -> str:  # noqa: ARG001
            prompts.append(prompt)
            return "ок"

        api._collect_via_live_page = _collect
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file from disk",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                },
            }
        ]
        first_messages = [
            {"role": "system", "content": "Ты помощник."},
            {"role": "user", "content": "прочитай app.py"},
        ]
        first = self.client.post(
            "/v1/chat/completions", json={"messages": first_messages, "tools": tools, "tool_choice": "auto"}
        )
        self.assertEqual(first.status_code, 200, first.text)

        second_messages = first_messages + [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path":"app.py"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "name": "read_file", "content": "print('hi')"},
        ]
        second = self.client.post(
            "/v1/chat/completions", json={"messages": second_messages, "tools": tools, "tool_choice": "auto"}
        )
        self.assertEqual(second.status_code, 200, second.text)

        self.assertEqual(len(prompts), 2)
        self.assertIn("[TOOL CALLING]", prompts[0])
        self.assertIn("[SYSTEM]\nТы помощник.", prompts[0])
        self.assertIn("прочитай app.py", prompts[0])
        self.assertNotIn("[SYSTEM]", prompts[1])
        self.assertNotIn("прочитай app.py", prompts[1])
        self.assertNotIn("Read a file from disk", prompts[1])
        self.assertIn("[TOOL RESULT name=read_file id=call_1]\nprint('hi')", prompts[1])
        self.assertLess(len(prompts[1]), len(prompts[0]))
        self.assertEqual(api._PRIMED_COUNT, len(second_messages))

    # --- stream -----------------------------------------------------------
    def test_stream_plain_text(self):
        self._mock_deepseek(["При", "Привет", "Привет, мир!"])
        response = self.client.post(
            "/v1/chat/completions",
            json={"stream": True, "messages": [{"role": "user", "content": "привет"}]},
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("text/event-stream", response.headers["content-type"])
        chunks = _tool_json_stream(response.text)
        self.assertEqual(_assemble_content(chunks), "Привет, мир!")
        payloads = _sse_chunks(response.text)
        self.assertEqual(payloads[-1], "[DONE]")
        finishes = [c["choices"][0]["finish_reason"] for c in chunks if c["choices"]]
        self.assertEqual(finishes[-1], "stop")

    def test_stream_dsml_tool_call_has_no_leak(self):
        raw = (
            "Сейчас прочитаю файл.\n"
            "< | | DSML | | calls>\n"
            '< | | DSML | | invoke name="read_file">\n'
            '< | | DSML | | parameter name="path" string="false">app.py</ | | DSML | | parameter>\n'
            "</ | | DSML | | invoke>\n"
            "</ | | DSML | | calls>"
        )
        self._mock_deepseek(
            [
                "Сейчас прочитаю файл.\n",
                "Сейчас прочитаю файл.\n< | | DS",
                raw,
            ],
            final=raw,
        )
        response = self.client.post(
            "/v1/chat/completions",
            json={
                "stream": True,
                "messages": [{"role": "user", "content": "прочитай app.py"}],
                "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}],
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertNotIn("DSML", response.text)
        self.assertNotIn("| |", response.text)
        self.assertNotIn("<<<", response.text)

        chunks = _tool_json_stream(response.text)
        self.assertEqual(_assemble_content(chunks), "Сейчас прочитаю файл.\n")

        tool_chunks = [
            part
            for chunk in chunks
            for choice in chunk["choices"]
            for part in (choice["delta"].get("tool_calls") or [])
        ]
        self.assertEqual(tool_chunks[0]["function"]["name"], "read_file")
        self.assertEqual(tool_chunks[0]["index"], 0)
        args_json = "".join(part["function"].get("arguments", "") for part in tool_chunks)
        self.assertEqual(json.loads(args_json), {"path": "app.py"})

        finishes = [c["choices"][0]["finish_reason"] for c in chunks if c["choices"]]
        self.assertEqual(finishes[-1], "tool_calls")
        self.assertEqual(_sse_chunks(response.text)[-1], "[DONE]")

    def test_stream_tool_call_without_prose(self):
        raw = '<<<TOOL_CALL>>>{"name":"list_dir","arguments":{"path":"."}}<<<END_TOOL_CALL>>>'
        self._mock_deepseek(["<<<", "<<<TOOL_CALL>>>{\"name\":\"list_dir\"", raw], final=raw)
        response = self.client.post(
            "/v1/chat/completions",
            json={"stream": True, "messages": [{"role": "user", "content": "список файлов"}]},
        )
        self.assertNotIn("TOOL_CALL", response.text)
        self.assertEqual(response.status_code, 200, response.text)
        chunks = _tool_json_stream(response.text)
        self.assertEqual(_assemble_content(chunks), "")
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "tool_calls")

    def test_stream_include_usage(self):
        self._mock_deepseek(["Ответ"])
        response = self.client.post(
            "/v1/chat/completions",
            json={
                "stream": True,
                "stream_options": {"include_usage": True},
                "messages": [{"role": "user", "content": "привет"}],
            },
        )
        chunks = _tool_json_stream(response.text)
        usage_chunks = [c for c in chunks if c.get("usage")]
        self.assertEqual(len(usage_chunks), 1)
        self.assertEqual(usage_chunks[0]["choices"], [])

    def test_stream_ui_error_is_reported_in_stream(self):
        async def _broken(prompt: str, on_snapshot=None) -> str:  # noqa: ARG001
            raise api.DeepSeekUIError("Таймаут ожидания ответа DeepSeek")

        api._collect_via_live_page = _broken
        response = self.client.post(
            "/v1/chat/completions",
            json={"stream": True, "messages": [{"role": "user", "content": "x"}]},
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn("Таймаут", response.text)
        self.assertEqual(_sse_chunks(response.text)[-1], "[DONE]")

    # --- прочие эндпоинты -------------------------------------------------
    def test_health(self):
        payload = self.client.get("/health").json()
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["version"], api.VERSION)
        self.assertIn(payload["provider"], ("deepseek", "qwen"))
        self.assertTrue(payload["chat_url"])
        self.assertTrue(payload["tool_calling"])
        self.assertTrue(payload["streaming"])

    def test_models(self):
        payload = self.client.get("/v1/models").json()
        ids = [item["id"] for item in payload["data"]]
        self.assertIn(api.DEFAULT_MODEL, ids)
        self.assertIn(api.PROVIDER, ("deepseek", "qwen"))

    def test_auth_is_enforced_when_api_key_set(self):
        api.API_KEY = "secret"
        unauthorized = self.client.get("/v1/models")
        self.assertEqual(unauthorized.status_code, 401)
        authorized = self.client.get("/v1/models", headers={"authorization": "Bearer secret"})
        self.assertEqual(authorized.status_code, 200)

    def test_new_chat_reloads_page(self):
        page = _FakePage()

        async def _fake_ensure_page():
            return page

        api._ensure_page = _fake_ensure_page
        original_sleep = api.asyncio.sleep

        async def _fast_sleep(_seconds: float) -> None:
            return None

        api.asyncio.sleep = _fast_sleep
        try:
            response = self.client.post("/new-chat")
        finally:
            api.asyncio.sleep = original_sleep
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(response.json()["ok"])
        self.assertEqual(page.goto_calls, [api.DEEPSEEK_URL])

    def test_new_chat_resets_delta_state(self):
        api._PRIMED_COUNT = 3
        page = _FakePage()

        async def _fake_ensure_page():
            return page

        api._ensure_page = _fake_ensure_page
        original_sleep = api.asyncio.sleep

        async def _fast_sleep(_seconds: float) -> None:
            return None

        api.asyncio.sleep = _fast_sleep
        try:
            response = self.client.post("/new-chat")
        finally:
            api.asyncio.sleep = original_sleep
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(api._PRIMED_COUNT, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
