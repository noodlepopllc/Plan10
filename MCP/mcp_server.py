import os
from plan10.lib.config import load_environ
load_environ()

from pathlib import Path
from functools import partial
from mcp.server.mcpserver import MCPServer
mcp = MCPServer("DirectorMMH3")

# --- Helper to load generators dynamically based on environment ---
def _setup_generators():
    ANIME = os.environ.get("ANIME", "False") != "False"
    if ANIME:
        from plan10.lib.anime_gen import GenerateImage, CreateCharacterSheet, CreateBackground, CreatePortrait
    elif os.environ.get('IMAGE_GEN', 'KLEIN') == 'QWEN21':
        from plan10.lib.qwen21 import GenerateImage, CreateCharacterSheet, CreateBackground, CreatePortrait
    else:
        from plan10.lib.image_gen import GenerateImage, CreateCharacterSheet, CreateBackground, CreatePortrait
    
    from plan10.lib.dialog import DesignVoice
    return {
        'bg': CreateBackground, 'char': CreateCharacterSheet, 'ff': GenerateImage,
        'item': GenerateImage, 'audio': partial(DesignVoice, long=True), 'portrait': CreatePortrait
    }

# --- Core Logic Extracted from director_mmh3.py ---
def _build_and_extract(script_text: str, output_dir: str, low_vram: bool):
    from plan10.lib.director_mmh3 import SmartVideoPromptBuilder
    
    base_dir = Path.cwd() / output_dir
    (base_dir / "images").mkdir(parents=True, exist_ok=True)
    (base_dir / "audio").mkdir(parents=True, exist_ok=True)
    
    builder = SmartVideoPromptBuilder().load_script(
        script_text, 
        base_dir=str(base_dir.resolve()), 
        input_dir=str(Path.cwd()),
        generators=_setup_generators(), 
        low_vram=low_vram
    )
    
    final_prompt = builder.generate(low_vram)
    
    img_refs, start_image = [], False
    if builder.first_frame_label and builder.first_frame_label in builder.entities:
        ff_data = builder.entities[builder.first_frame_label]
        if ff_data["path"] and os.path.exists(ff_data["path"]):
            img_refs.append(ff_data["path"])
            start_image = True
            
    for label, data in builder.entities.items():
        if label != builder.first_frame_label and data["path"] and os.path.exists(data["path"]):
            img_refs.append(data["path"])
            
    if not low_vram:
        for portrait_path in builder.portrait_manager.get_paths():
            if os.path.exists(portrait_path): img_refs.append(portrait_path)
                
    aud_refs = [data["path"] for data in builder.used_audio_refs.values() if os.path.exists(data["path"])]
    
    return builder, final_prompt, [str(Path(r).resolve()) for r in img_refs], [str(Path(r).resolve()) for r in aud_refs], start_image


# --- MCP TOOLS ---

SCRIPT_FORMAT_GUIDE = """
FORMAT RULES:
- Each line is a command. Fields are separated by a pipe `|`.
- Comments start with `#`.
- Use `-` for the file path to auto-generate the asset from the prompt.
- Labels must be single, lowercase words (e.g., 'barn', 'blondie').

VALID COMMANDS:
1. bg | label | path | prompt          (Background environment)
2. char | label | path | prompt        (Character sheet)
3. item | label | path | prompt        (Prop or object)
4. ff | label | path | prompt          (First frame / starting composition frame)
5. audio | label | path | target_char | voice_desc  (Voice reference, target_char must match a 'char' label)
6. portrait | label | path | target_char | extra_desc (Facial identity reference)
7. prompt | style_description          (Overall cinematic style, lighting, camera vibe)
8. soundscape | description            (Ambient sounds and non-diegetic music)
9. shot | description [duration_sec]   (Shot action. Duration is optional, default is 2.0s)
10. summary | text                     (Brief overall scene summary)

EXAMPLE SCRIPT:
# --- ASSETS ---
ff | start_frame | - | a wide cinematic shot of a rustic barn at golden hour, empty
bg | barn | - | the inside of a rustic barn, dust motes in light beams
char | blondie | - | a medium shot of a blonde woman in a white sundress
char | red | images/red_woman.png | a medium shot of a red haired woman in blue jeans
item | dog | - | a fluffy samoyed dog

# --- AUDIO & PORTRAITS ---
audio | voice_red | - | red | female, young adult, moderate pitch, calm
portrait | red_port | - | red | sharp focus on facial features, red hair, freckles

# --- CONTEXT ---
prompt | Realistic cinematic style, warm golden hour lighting, anamorphic lens.
soundscape | Ambient wind, soft acoustic guitar, distant roosters.

# --- SHOTS ---
shot | The camera pushes in on blondie holding a treat, red stands beside her with arms crossed inside barn environment | 3.0
shot | The dog runs and jumps up to grab the treat from blondie inside barn environment | 2.0
shot | Camera pushes in on red as she speaks [English] "You spoil him." She stands with mouth closed. | 4.0
"""

# --- MCP TOOLS ---

@mcp.tool(description=f"""
Compiles a raw director script into an .mmh3 prompt and generates missing assets.

{SCRIPT_FORMAT_GUIDE}

Args:
    script_text: The full multi-line director script following the format above.
    output_dir: Directory to save generated images/audio (default: "feedback_output").
    low_vram: If True, skips heavy portrait processing and resizes images.
""")
def compile_script(script_text: str, output_dir: str = "feedback_output", low_vram: bool = False) -> str:
    try:
        _, final_prompt, _, _, _ = _build_and_extract(script_text, output_dir, low_vram)
        return f"SUCCESS. Compiled Prompt:\n\n{final_prompt}"
    except Exception as e:
        return f"ERROR compiling script: {str(e)}\n\nPlease check your syntax against the format guide."

@mcp.tool(description=f"""
Compiles the script, generates missing assets, and renders the final video.

{SCRIPT_FORMAT_GUIDE}

Args:
    script_text: The full multi-line director script following the format above.
    output_dir: Directory to save the output video.
    width: Video width in pixels (must be multiple of 32, e.g., 768, 864).
    height: Video height in pixels (must be multiple of 32, e.g., 576, 480).
    steps: Inference steps (4 for fast, 8+ for high quality).
    low_vram: If True, uses memory-optimized image processing.
    use_api: If True, sends job to local Minimax H3 API. If False, composes locally.
""")
def generate_video(
    script_text: str, output_dir: str = "feedback_output",
    width: int = 768, height: int = 576, steps: int = 4, 
    low_vram: bool = False, use_api: bool = False
) -> str:
    try:
        builder, final_prompt, img_refs, aud_refs, start_image = _build_and_extract(script_text, output_dir, low_vram)
        output_filename = str((Path.cwd() / output_dir / "output.mp4").resolve())
        
        if use_api:
            from plan10.lib.director_mmh3 import send
            send(final_prompt, img_refs, aud_refs, output=output_filename, start_image=start_image,
                 width=width, height=height, duration=builder.duration, steps=steps, debug=False)
            return f"SUCCESS: Video generation job sent to API. Output will be at: {output_filename}"
        else:
            from plan10.lib.mmh3 import compose_video
            result = compose_video(final_prompt, img_refs, aud_refs, output_filename, width, height, builder.duration)
            return f"SUCCESS: Video composed locally.\nResult: {result}\nOutput: {output_filename}"
    except Exception as e:
        return f"ERROR generating video: {str(e)}\n\nPlease check your syntax against the format guide."

if __name__ == "__main__":
    #mcp.run()
    mcp.run(transport="streamable-http") 