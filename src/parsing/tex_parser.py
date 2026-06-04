import re, os
from typing import List, Dict, Tuple
from dataclasses import dataclass
from enum import Enum

class SectionLevel(Enum):
    PART, CHAPTER, SECTION, SUBSECTION, SUBSUBSECTION, PARAGRAPH = range(6)


@dataclass
class LaTeXChunk:
    chunk_id: str
    text: str
    section_hierarchy: List[str]
    section_levels: List[SectionLevel]
    ref_tags: List[str]
    label_tags: List[str]
    token_count: int
    source_file: str
    byte_range: Tuple[int, int]


class LaTeXParser:
    SECTION_COMMANDS = {
        r'\\part\*?(?:\[.*?\])?\{(.*?)\}': SectionLevel.PART,
        r'\\chapter\*?(?:\[.*?\])?\{(.*?)\}': SectionLevel.CHAPTER,
        r'\\section\*?(?:\[.*?\])?\{(.*?)\}': SectionLevel.SECTION,
        r'\\subsection\*?(?:\[.*?\])?\{(.*?)\}': SectionLevel.SUBSECTION,
        r'\\subsubsection\*?(?:\[.*?\])?\{(.*?)\}': SectionLevel.SUBSUBSECTION,
        r'\\paragraph\*?(?:\[.*?\])?\{(.*?)\}': SectionLevel.PARAGRAPH,
    }
    REF_PATTERN = re.compile(r'\\ref\{([^}]+)\}')
    LABEL_PATTERN = re.compile(r'\\label\{([^}]+)\}')

    def __init__(self, max_tokens: int = 1000, tokens_per_word: float = 1.3):
        self.max_tokens = max_tokens
        self.tokens_per_word = tokens_per_word
        self.max_chars = int(max_tokens / tokens_per_word * 4.5)

    def _estimate_tokens(self, text: str) -> int:
        return max(1, int(len(text.split()) * self.tokens_per_word))

    def _extract_section_headers(self, content: str) -> List[Tuple[int, SectionLevel, str]]:
        headers = []
        for pattern, level in self.SECTION_COMMANDS.items():
            for match in re.finditer(pattern, content):
                headers.append((match.start(), level, match.group(1).strip()))
        return sorted(headers, key=lambda x: x[0])

    def _extract_labels_and_refs(self, text: str) -> Tuple[List[str], List[str]]:
        return self.LABEL_PATTERN.findall(text), self.REF_PATTERN.findall(text)

    def _build_section_hierarchy(self, headers: List[Tuple[int, SectionLevel, str]], pos: int) -> List[str]:
        hierarchy, current_levels = [], {}
        for h_pos, level, title in headers:
            if h_pos >= pos: break
            current_levels = {l: t for l, t in current_levels.items() if l.value <= level.value}
            current_levels[level] = title
        return [current_levels[level] for level in sorted(current_levels.keys(), key=lambda x: x.value)]

    def _hybrid_chunk_section(self, content: str, start_pos: int, end_pos: int,
                                    section_hierarchy: List[str], section_levels: List[SectionLevel],
                                    doc_id: str, section_idx: int) -> Tuple[List[LaTeXChunk], int]:
            
            chunks = []
            section_content = content[start_pos:end_pos]
            paragraphs = re.split(r'\n\s*\n+', section_content)
            
            current_chunk, chunk_in_section = "", 1
            # Initialize at start_pos
            current_chunk_start = start_pos 
     

            for para in paragraphs:
                para_tokens = self._estimate_tokens(para)
                current_tokens = self._estimate_tokens(current_chunk)
                
                if current_tokens > 0 and current_tokens + para_tokens > self.max_tokens:
                    # Flush the current chunk
                    labels, refs = self._extract_labels_and_refs(current_chunk)
                    chunks.append(LaTeXChunk(
                        chunk_id=f"{doc_id}_{section_idx}.{chunk_in_section}", 
                        text=current_chunk.strip(),
                        section_hierarchy=section_hierarchy.copy(), 
                        section_levels=section_levels.copy(),
                        ref_tags=refs, 
                        label_tags=labels, 
                        token_count=current_tokens,
                        source_file=doc_id, 
                        byte_range=(current_chunk_start, current_chunk_start + len(current_chunk))
                    ))
                    chunk_in_section += 1
                    
                    # Update tracker: move start to the beginning of the new paragraph
                    # We find the new starting position by calculating the offset
                    current_chunk_start = start_pos + section_content.find(para)
                    current_chunk = para
                else:
                    # Accumulate
                    if not current_chunk:
                        current_chunk_start = start_pos + section_content.find(para)
                        current_chunk = para
                    else:
                        current_chunk += "\n\n" + para

            # Handle last chunk
            if current_chunk.strip():
                labels, refs = self._extract_labels_and_refs(current_chunk)
                chunks.append(LaTeXChunk(
                    chunk_id=f"{doc_id}_{section_idx}.{chunk_in_section}", 
                    text=current_chunk.strip(),
                    section_hierarchy=section_hierarchy.copy(), 
                    section_levels=section_levels.copy(),
                    ref_tags=refs, 
                    label_tags=labels, 
                    token_count=self._estimate_tokens(current_chunk),
                    source_file=doc_id, 
                    byte_range=(current_chunk_start, end_pos)
                ))
                chunk_in_section += 1
                
            return chunks, chunk_in_section

    def parse_tex_file(self, file_path: str, doc_id: str) -> List[LaTeXChunk]:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = re.sub(r'%.*$', '', f.read(), flags=re.MULTILINE)
        except Exception as e:
            print(f"❌ Error reading {file_path}: {e}")
            return []

        headers = self._extract_section_headers(content)
        if not headers:

             return self._hybrid_chunk_section(content, 0, len(content), [], [], doc_id, 0)[0]

        all_chunks = []
        global_chunk_idx = 0 # Track globally across sections

        for i, (pos, level, title) in enumerate(headers):
            section_idx = i+1
            section_hierarchy = self._build_section_hierarchy(headers, pos)
            section_levels = [SectionLevel(level.value) for level in [h[1] for h in headers if h[0] <= pos]]
            section_end = min([headers[j][0] for j in range(i+1, len(headers)) if headers[j][1].value <= level.value] or [len(content)])
            section_chunks, global_chunk_idx = self._hybrid_chunk_section(
                content, pos, section_end, section_hierarchy, section_levels, doc_id, section_idx
            )
            all_chunks.extend(section_chunks)

        print(f"✅ {file_path}: {len(all_chunks)} chunks")
        return all_chunks

    def parse_folder(self, folder_path: str, recursive: bool = True) -> Dict[str, List[LaTeXChunk]]:
        if not os.path.exists(folder_path):
            print(f"❌ Folder not found: {folder_path}")
            return {}

        all_chunks = {}
        for root, dirs, files in (os.walk(folder_path) if recursive else [(folder_path, [], os.listdir(folder_path))]):
            for file in files:
                if file.endswith('.tex'):
                    file_path = os.path.join(root, file)
                    doc_id = os.path.relpath(file_path, folder_path).replace('\\', '/').replace('.tex', '').replace('/', '_')
                    chunks = self.parse_tex_file(file_path, doc_id)
                    if chunks:
                        all_chunks[doc_id] = chunks

        print(f"📂 Total: {sum(len(c) for c in all_chunks.values())} chunks from {len(all_chunks)} documents")
        return all_chunks
