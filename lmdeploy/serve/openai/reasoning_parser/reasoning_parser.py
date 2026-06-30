# Copyright (c) OpenMMLab. All rights reserved.
# modified from https://github.com/vllm-project/vllm/tree/v0.7.3/vllm/entrypoints/openai/reasoning_parsers
from functools import cached_property
from typing import Dict, Optional, Sequence, Tuple, Union

from mmengine import Registry

from lmdeploy.serve.openai.protocol import ChatCompletionRequest, DeltaMessage

ReasoningParserManager = Registry('reasoning_parser', locations=['lmdeploy.serve.openai.reasoning_parser'])


def needs_leading_newline(text: str) -> bool:
    """Check if the text needs a leading newline for proper Markdown structure.

    Returns True if text starts with Markdown elements that require being on a
    new line, such as:
    - Table separator: |---|---|
    - List items: - item, * item, 1. item
    - Code blocks: ``` or ~~~
    - Blockquotes: >
    - Horizontal rules: ---, ***, ___

    This is a shared utility function used by multiple reasoning parsers to
    preserve Markdown structure when removing extra newlines.
    """
    if not text:
        return False

    # Check for table separator line: |---|---|
    # Must validate it's actually a separator (only contains |, -, :, spaces)
    if text.startswith('|'):
        stripped_line = text.split('\n')[0].strip()
        # Table separator row should only contain |, -, : and spaces
        if all(c in '|-: ' for c in stripped_line) and '---' in stripped_line:
            return True

    stripped = text.lstrip()
    if not stripped:
        return False

    # Check for list items: - item, * item, + item
    if stripped.startswith(('- ', '* ', '+ ')):
        return True

    # Check for numbered list: 1. item (digit followed by . and space)
    if stripped[0].isdigit():
        dot_idx = stripped.find('. ')
        if dot_idx > 0 and dot_idx < 5:
            return True

    # Check for code block: ``` or ~~~
    if stripped.startswith(('```', '~~~')):
        return True

    # Check for blockquote: >
    if stripped.startswith('>'):
        return True

    # Check for horizontal rule: ---, ***, ___ (at line start)
    if stripped.startswith(('---', '***', '___')):
        return True

    return False


class ReasoningParser:

    def __init__(self, tokenizer: object):
        self.model_tokenizer = tokenizer

    @cached_property
    def vocab(self) -> Dict[str, int]:
        # NOTE: Only PreTrainedTokenizerFast is guaranteed to have .vocab
        # whereas all tokenizers have .get_vocab()
        return self.model_tokenizer.get_vocab()

    def extract_reasoning_content_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
        **kwargs,
    ) -> Union[DeltaMessage, None]:
        """Instance method that should be implemented for extracting reasoning
        from an incomplete response; for use when handling reasoning calls and
        streaming.

        Has to be an instance method because  it requires state - the current tokens/diffs, but also the information
        about what has previously been parsed and extracted (see constructor)
        """
        raise NotImplementedError('ReasoningParser.extract_reasoning_content_streaming '
                                  'has not been implemented!')

    def extract_reasoning_content(self, model_output: str, request: ChatCompletionRequest,
                                  **kwargs) -> Tuple[Optional[str], Optional[str]]:
        """Extract reasoning content from a complete model-generated string.

        Used for non-streaming responses where we have the entire model response
        available before sending to the client.

        Args:
            model_output (str): The model-generated string to extract reasoning content from.
            request (ChatCompletionRequest): he request object that was used to generate the model_output.

        Returns:
            reasoning_content (str | None): The reasoning content.
            final_output (str | None): The content.
        """
        raise NotImplementedError('ReasoningParser.extract_reasoning_content '
                                  'has not been implemented!')
