from plan10.lib.config import load_environ
load_environ()

from PIL import Image

import asyncio, logging, os, random, json, math, requests
from time import sleep
import librosa

from pathlib import Path

from plan10.lib.util import video_to_img, fix_minimax_audio, to_absolute
from plan10.lib.image_analysis import AnalyzeImage, EnhancePrompt, translate_to_audio_prompt

from plan10.lib.image_gen import add_metadata_char

from plan10.lib.util import transcribe

def validate_speech_with_whisper(video_path: str, expected_text: str) -> dict:
    """
    Transcribe video with Whisper and validate against expected text.
    
    Returns:
        dict with keys:
        - complete: bool (whether the full phrase was spoken)
        - transcribed: str (what Whisper heard)
        - completion_ratio: float (0.0 to 1.0, how much of the text was spoken)
    """
    # Transcribe directly from video (your transcribe function handles mp4)
    segments = transcribe(video_path, detailed=False)
    transcribed_text = ' '.join(segments).strip()
    
    # Normalize both texts for comparison
    expected_normalized = normalize_text(expected_text)
    transcribed_normalized = normalize_text(transcribed_text)
    
    # Calculate completion ratio
    completion_ratio = calculate_completion_ratio(expected_normalized, transcribed_normalized)
    
    # Consider complete if 85% or more of the text was spoken
    is_complete = completion_ratio >= 0.85
    
    return {
        'complete': is_complete,
        'transcribed': transcribed_text,
        'completion_ratio': completion_ratio,
        'expected': expected_text
    }

from difflib import SequenceMatcher

def normalize_text(text: str) -> str:
    """Normalize text for comparison: lowercase, remove punctuation, extra spaces."""
    import re
    text = text.lower()
    # Remove punctuation but keep apostrophes in contractions
    text = re.sub(r'[^\w\s\']', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def words_similar(word1: str, word2: str, threshold: float = 0.8) -> bool:
    """Check if two words are similar enough to be considered the same."""
    # Exact match
    if word1 == word2:
        return True
    
    # Handle common variations
    # "m'lady" vs "milady"
    w1_clean = word1.replace("'", "").replace("'", "")
    w2_clean = word2.replace("'", "").replace("'", "")
    if w1_clean == w2_clean:
        return True
    
    # Fuzzy match using SequenceMatcher
    ratio = SequenceMatcher(None, word1, word2).ratio()
    return ratio >= threshold

def calculate_completion_ratio(expected: str, transcribed: str) -> float:
    """
    Calculate how much of the expected text appears in the transcription.
    Uses fuzzy word-level comparison for robustness.
    """
    if not expected:
        return 1.0
    if not transcribed:
        return 0.0
    
    expected_words = expected.split()
    transcribed_words = transcribed.split()
    
    # Count how many expected words appear in transcription (in order, with fuzzy matching)
    matched = 0
    trans_idx = 0
    
    for exp_word in expected_words:
        # Look for this word in remaining transcription (with fuzzy matching)
        found = False
        while trans_idx < len(transcribed_words):
            if words_similar(exp_word, transcribed_words[trans_idx]):
                matched += 1
                trans_idx += 1
                found = True
                break
            trans_idx += 1
        
        # If we didn't find it, continue searching from where we left off
        # (don't reset trans_idx, maintain sequential order)
    
    return matched / len(expected_words)

WIDTH = int(os.environ.get("WIDTH", "832"))
HEIGHT = int(os.environ.get("HEIGHT", "480"))
SEED = int(os.environ.get("SEED", "-1"))
ANIME = "_anime" if os.environ.get("ANIME","False") != "False" else ""
ARC = os.environ.get("LTX","False") == "ARC"
MMH3 = os.environ.get('MMH3','False') != 'False'
VERBOSE = os.environ.get('VERBOSE','False') != 'False'
DISTILLED = 'DISTILLED' in  os.environ.get('LTX','False')

if ANIME:
    from plan10.lib.anime_gen import GenerateImage
else:
    from plan10.lib.image_gen import GenerateImage

BRIEF = os.environ.get("BRIEF","False") != "False"

enhance_path = f'./system/ltx_enhancer_minimal{ANIME}.txt' if BRIEF else f'./system/ltx_enhancer{ANIME}.txt'

if MMH3:
    enhance_path = './system/mmh3_enhancer.txt'

def norm(p):
    if not p:
        return ''
    return str(Path(p).resolve())

tool_dialog = "ltx2_22B_distilled_1_1" if DISTILLED else "ltx2_22B_1_1"
tool = "ltx2_25_22B_distilled" if DISTILLED else "ltx2_25_22B"

def i2v_ltx2(prompt='', media='', end='', output='output.mp4', 
                  duration_sec=5, width=WIDTH, height=HEIGHT, seed=-1):

    args = requests.get("http://127.0.0.1:8080/defaults/ltx2_25_22B_distilled").json()

    if media:
        desc = AnalyzeImage(media, "Briefly describe this image, background and character, no more than 50 words")['analysis']
        audio_desc = translate_to_audio_prompt(desc)
        sfx_modifiers = ", realistic sound effects only, crisp SFX, ambient background noise, completely devoid of music, no BGM, no instruments"
        final_prompt = f"{prompt} {audio_desc} {sfx_modifiers}" if prompt else "ambient sound effects, SFX, absolute no music"
    else:
        final_prompt = prompt
    
    # Purged "silent or muted audio" to allow empty spaces, heavily punished music architecture
    negative_prompt = (
        "text, subtitles, lyrics, captions, on-screen text, logo, " # Text
        "music, song, soundtrack, singing, talking, speech, voice, "
        "blurry, out of focus, overexposed, underexposed, low contrast, washed out colors, excessive noise, "
        "grainy texture, poor lighting, flickering, motion blur, distorted proportions, unnatural skin tones, "
        "deformed facial features, asymmetrical face, missing facial features, extra limbs, disfigured hands, "
        "wrong hand count, artifacts around text, inconsistent perspective, camera shake, incorrect depth of "
        "field, background too sharp, background clutter, distracting reflections, harsh shadows, inconsistent "
        "lighting direction, color banding, cartoonish rendering, 3D CGI look, unrealistic materials, uncanny "
        "valley effect, incorrect ethnicity, wrong gender, exaggerated expressions, wrong gaze direction, "
        "mismatched lip sync, music, background music, BGM, melody, song, soundtrack, musical instruments, synth, "
        "singing, vocals, rhythm, beats, distorted voice, robotic voice, echo, background noise, off-sync audio, "
        "incorrect dialogue, added dialogue, repetitive speech, jittery movement, awkward pauses, incorrect timing, "
        "unnatural transitions, inconsistent framing, tilted camera, flat lighting, inconsistent tone, "
        "cinematic oversaturation, stylized filters, or AI artifacts."
    )


    args['output_dir'] = norm(Path(output).parent)
    args['output_filename'] = Path(output).name
    args['prompt'] = final_prompt
    if media:
        args['image_prompt_type'] =  'SE' if end else 'S'
        args['image_start'] = norm(media)
        if end:
            args['image_end'] = norm(end)

    args['resolution'] = f'{width}x{height}'
    args['video_length'] = (duration_sec * 24) + 1 
    args["multi_prompts_gen_type"] = "FG"
    args['num_inference_steps'] = 8 if DISTILLED else 30
    args['guidance_scale'] = 1.0 if DISTILLED else 3.0
    args['seed'] = SEED
    print(args)
    job_id = requests.post("http://127.0.0.1:8080/run", json=args).json()
    print(job_id)

    last = ''
    dedupe_updates = set([])
    while status := requests.get(f"http://127.0.0.1:8080/status/{job_id}").json()[-1] in ("pending","running"):
        sleep(5)
        update = requests.get(f"http://127.0.0.1:8080/updates/{job_id}").json()
        if update:
            update = update[0].strip()
            if update not in dedupe_updates:
                dedupe_updates.add(update)
                print(update)
    print(requests.get(f"http://127.0.0.1:8080/status/{job_id}").json()[-2:])


def i2v_h3(prompt='', media='', end='', output='output.mp4', 
                  duration_sec=5, width=WIDTH, height=HEIGHT, seed=-1):


    tool = "minimax_h3_fl2va_pruned"

    args = requests.get(f"http://127.0.0.1:8080/defaults/{tool}").json()

    if media:
        desc = AnalyzeImage(media, "Briefly describe this image, background and character, no more than 50 words")['analysis']
    else:
        desc = prompt
    audio_desc = translate_to_audio_prompt(desc)

    # Force explicit SFX and ban melody structure in the positive prompt
    sfx_modifiers = ", realistic sound effects only, crisp SFX, ambient background noise, completely devoid of music, no BGM, no instruments"
    final_prompt = f"{prompt} {audio_desc}" # {sfx_modifiers}" if prompt else "ambient sound effects, SFX, absolute no music"

    frames = (((duration_sec * 24) // 17) * 17) + 5
    frames = 107 if frames < 107 else frames


    args['output_dir'] = norm(Path(output).parent)
    args['output_filename'] = Path(output).name
    args['prompt'] = final_prompt
    if media or end:
        args['image_prompt_type'] = ''
        if media:
            args['image_start'] = norm(media)
        args['image_prompt_type'] +=  'S'
        if end:
            args['image_end'] = norm(end)
            args['image_prompt_type'] +=  'E'
    args['resolution'] = f'{width}x{height}'
    args['video_length'] = frames
    args["activated_loras"] = ["minimax_h3_larryvrh_v4_step600_ema.safetensors"]
    args["loras_multipliers"] = "1.0|"
    args["guidance_scale"] = 1
    args["num_inference_steps"] = 4
    args["multi_prompts_gen_type"] = "FG"
    print(args)
    job_id = requests.post("http://127.0.0.1:8080/run", json=args).json()
    print(job_id)

    last = ''
    dedupe_updates = set([])
    while status := requests.get(f"http://127.0.0.1:8080/status/{job_id}").json()[-1] in ("pending","running"):
        sleep(5)
        update = requests.get(f"http://127.0.0.1:8080/updates/{job_id}").json()
        if update:
            update = update[0].strip()
            if update not in dedupe_updates:
                dedupe_updates.add(update)
                print(update)
    print(requests.get(f"http://127.0.0.1:8080/status/{job_id}").json()[-2:])

i2v = i2v_h3 if MMH3 else i2v_ltx2

def GenerateVideo(prompt='', media='', output='output.mp4', 
                  duration_sec=5, width=WIDTH, height=HEIGHT, seed=-1, enhance=False):

        print(f"PROMPT: {prompt}")
        
        if isinstance(prompt, list):
            prompt = prompt.pop()
        
        start_image = ''
        end_image = None

        '''
        if not media:
            GenerateImage(prompt = prompt, output='first_frame.png', width=width, height=height, seed=seed)
            media='first_frame.png'
        '''

        if isinstance(media, list) and len(media):
            start_image = media.pop(0)
            if len(media) > 0:
                end_image = video_to_img(media.pop(), width, height, True, False)
        elif media:
            start_image = to_absolute(media)

        print(f"MEDIA: {start_image}")

        original_prompt = prompt

        width = int(width)
        height = int(height)
        seed = int(seed)
        duration_sec = int(duration_sec)
        fps = 24

        if seed == -1:
            seed = random.randint(0,1000000)

        total_frames = (duration_sec * fps) + 1

        print(f"\n🎬 Generating {total_frames/fps:.1f}s video ({total_frames} frames)")
        print(f"   Resolution: {width}x{height}")

        if start_image:
            current_source = video_to_img(start_image, width, height, True, True)
            current_source.save(f'{os.getcwd()}/tmp.png')

        last = None
        if end_image:
            last = f'{os.getcwd()}/tmp_end.png'
            end_image.save(last)

        if not prompt:
            prompt = "The characters stand and act naturally. "

        if enhance and media:
            eprompt = EnhancePrompt('tmp.png', prompt, enhance_path)
        else:
            eprompt = prompt

        print("CURRENT PROMPT: ",eprompt)

        try:
            if MMH3:
                i2v(eprompt, f'{os.getcwd()}/tmp.png' if start_image else '', last, output, 
                        duration_sec, width, height, seed)
            else:
                i2v(eprompt, f'{os.getcwd()}/tmp.png' if start_image else '', last, output, 
                            duration_sec, width, height, seed)

            description = ''
                
            # Post-processing
            if os.environ.get('BATCH', 'False') == 'False':
                tmp_img = video_to_img(to_absolute(output), width, height)
                tmp_img.save('tmp.png')
                description = AnalyzeImage('tmp.png', "Briefly describe this image, no more than 100 words")['analysis']
            
            return {
                "status": "success",
                "output_path": output,
                "frames": (duration_sec * fps) + 1,
                "description": description,
                "prompt": eprompt
            }
            
        except Exception as e:
            print(f"❌ Error: {e}")
            raise

def s2v_ltx(prompt='', media='', end_image='', audio='', text='', output='output.mp4', 
                  duration_sec=5, width=WIDTH, height=HEIGHT, seed=-1):

    model = tool_dialog

    args = requests.get(f"http://127.0.0.1:8080/defaults/{tool_dialog}").json()

    desc = AnalyzeImage(media, "Briefly describe this image, background and character, no more than 10 words")['analysis']
    audio_desc = translate_to_audio_prompt(desc)

    #newprompt = f"[VISUAL]: Static Shot. Locked tripod shot. Camera remains completely stationary throughout the clip. No zooming, no dolly movement, no panning, no tilting. {desc} {prompt} Lips moving in perfect sync with the audio. Character begins speaking immediately on the first frame of the video. \n[SPEECH]: {text}.\n[SOUNDS]: {audio_desc}."
    #newprompt = f"[VISUAL]: Static Shot. Locked tripod shot. Camera remains completely stationary throughout the clip. No zooming, no dolly movement, no panning, no tilting. {desc} {prompt} Character begins speaking immediately on the first frame of the video. \n[SPEECH]: {text}.\n[SOUNDS]: {audio_desc}."
    newprompt = f"[VISUAL]: {desc} {prompt} \n[SPEECH]: {text}.\n[SOUNDS]: {audio_desc}."
    print(newprompt)

    args['output_dir'] = norm(Path(output).parent)
    args['output_filename'] = Path(output).name
    args['prompt'] = newprompt
    if media:
        args['image_prompt_type'] =  'SE' if end_image else 'S'
        args['image_start'] = norm(media)
        if end_image:
            args['image_end'] = norm(end_image)
    args['guidance_phases'] = 1 if 'DISTILLED:1' in os.environ['LTX'] else 2
    args['num_inference_steps'] = 8 if DISTILLED else 30
    args['guidance_scale'] = 1.0 if DISTILLED else 3.0
    args['audio_guidance_scale'] = 3.0
    #args['prompt_enhancer'] = 'TI'
    args['audio_prompt_type'] = 'A1OF'
    args['audio_guide'] = audio
    args['activated_loras'] = ["id-lora-celebvhq-ltx2.3.safetensors"] #["id-lora-talkvid-ltx2.3 .safetensors"] 
    args["multi_prompts_gen_type"] = "FG"
    args['loras_multipliers'] = '0.75|' if DISTILLED else '1.0|'
    args['seed'] = SEED

    #args['audio_source'] = None
    #args['audio_prompt_type'] = 'A'

    args['resolution'] = f'{width}x{height}' #'720x1280' if height > width else '1280x720'
    args['video_length'] = (duration_sec * 24) + 1 
    print(args)
    job_id = requests.post("http://127.0.0.1:8080/run", json=args).json()
    print(job_id)

    last = ''
    dedupe_updates = set([])
    while status := requests.get(f"http://127.0.0.1:8080/status/{job_id}").json()[-1] in ("pending","running"):
        sleep(5)
        update = requests.get(f"http://127.0.0.1:8080/updates/{job_id}").json()
        if update:
            update = update[0].strip()
            if update not in dedupe_updates:
                dedupe_updates.add(update)
                print(update)
    print(requests.get(f"http://127.0.0.1:8080/status/{job_id}").json()[-2:])

def s2v_h3(prompt='', media='', end_image='', audio='', text='', output='output.mp4', 
                  duration_sec=5, width=WIDTH, height=HEIGHT, seed=-1):
    transcript = ''
    cam_desc = ''
    if not text:
        from plan10.lib.dialog import transcribe
        y, sr = librosa.load(audio, sr=None)
        duration_sec = int(math.ceil(librosa.get_duration(y=y, sr=sr)) + 1)
        fixed_audio = audio
        segs = transcribe(audio)
        transcript = " ".join(segs)
    else:
        fixed_audio = audio 
        cam_desc = AnalyzeImage(media, "Briefly describe camera shot framing, return either closeup shot or medium shot")['analysis']

    desc = AnalyzeImage(media, "Briefly describe this image, background and character, no more than 50 words")['analysis']
    audio_desc = translate_to_audio_prompt(desc)

    lipsync = ("subject_definitions:\n <Subject 1> is the person in <Picture 1> and appears in [Shot 1], preserving their exact identity, facial features, skin tone, hairstyle, body proportions, clothing, footwear, "
"and distinctive accessories.\n <Audio 1> provides the voice timbre, delivery, and lip-sync mapping. summary:\n"
f"spoken_text: \nThe narration spoken in <Audio 1> is: \"{transcript}\""
f''' <Picture 1> is the first frame of [Shot 1] static. The first frame of the video must match <Picture 1> exactly, including identical pose, head angle, hand position, body orientation, facial expression, and clothing folds, with zero deviation. \n'''
f''' The character faces the camera and speaks, with precise lip movements, jaw adjustments, and subtle facial micro-expressions perfectly synchronized to the cadence and dialogue of <Audio 1>.  \n'''
f''' After speaking, <Subject 1> {prompt} '''
f'''{"They continue to move naturally for the remainder of the video transitioning into <Picture 2> is the last frame of [Shot 1] static. After transitioning fully into <Picture 2>, the subject holds completely still with no additional motion for the remainder of the clip." if end_image else ''} \n'''
f''' overall_soundscape: {audio_desc} ''') 
    

    newprompt = ("subject_definitions:\n <Subject 1> is the person in <Picture 1> and appears in [Shot 1], preserving their exact identity, facial features, skin tone, hairstyle, body proportions, clothing, footwear, "
"and distinctive accessories.\n <Audio 1> is the voice timbre reference for <Subject 1>'s voice, containing a spoken voiceover. summary:\n"
f''' <Picture 1> is the first frame of [Shot 1] static {cam_desc} Camera focuses on <Subject 1> as they speak, keeping them clearly in frame. <Subject 1> remains stationary as they speak (S1) clearly <d>[English] {text} </d> \n'''
f''' After speaking, <Subject 1> {prompt} They continue to move naturally for the remainder of the video. \n overall_soundscape: {audio_desc} ''') 

    model = "minimax_h3_ref2va_pruned"

    args = requests.get(f"http://127.0.0.1:8080/defaults/{model}").json()
    print(newprompt if text else lipsync)

    args['output_dir'] = norm(Path(output).parent)
    args['output_filename'] = Path(output).name
    args["activated_loras"] = ["minimax_h3_larryvrh_v4_step600_ema.safetensors"]
    args["loras_multipliers"] = "1.0|"
    args['prompt'] = newprompt if text else lipsync
    args['image_refs'] = [norm(media), norm(end_image)] if end_image else [norm(media)]
    args["audio_guide"] = norm(fixed_audio)
    args["audio_prompt_type"] = "A"
    args["video_prompt_type"] = "I"
    args["multi_prompts_gen_type"] = "FG"
    args["num_inference_steps"] = 8 #if text else 4
    args["guidance_scale"] = 1
    args["guidance2_scale"] = 5
    args["guidance3_scale"] = 5
    args["model_switch_phase"] = 1
    args["alt_guidance_scale"] = 1
    args["audio_guidance_scale"] = 1
    args["audio_scale"] = 1
    args["sample_solver"] = "euler"
    args["embedded_guidance_scale"] = 1.5
    args['resolution'] = f'{width}x{height}'
    args['video_length'] = (((duration_sec * 24) // 17) * 17) + 5
    print(args)
    job_id = requests.post("http://127.0.0.1:8080/run", json=args).json()
    print(job_id)

    last = ''
    dedupe_updates = set([])
    while status := requests.get(f"http://127.0.0.1:8080/status/{job_id}").json()[-1] in ("pending","running"):
        sleep(5)
        update = requests.get(f"http://127.0.0.1:8080/updates/{job_id}").json()
        if update:
            update = update[0].strip()
            if update not in dedupe_updates:
                dedupe_updates.add(update)
                print(update)
    print(requests.get(f"http://127.0.0.1:8080/status/{job_id}").json()[-2:])

s2v = s2v_h3 if MMH3 else s2v_ltx

import math
from plan10.lib.util import estimate_f5_baseline_duration

def estimate_duration(text):
    """
    Estimate TTS duration using syllable count.
    Formula: ceil((syllables × 0.37) + 1.0) seconds
    """
    
    return math.ceil(estimate_f5_baseline_duration(text))


def GenerateTalkingVideo(
    prompt='',
    text='',
    audio='',
    media='',
    output='output.mp4',
    width=WIDTH,
    height=HEIGHT,
    seed=-1,
    max_duration=-1,
    max_attempts=5):
    print(f"PROMPT: {prompt}")
    
    if isinstance(prompt, list):
        prompt = prompt.pop()
    
    start_image = ''
    end_image = None

    if not media:
        GenerateImage(prompt=prompt, output='first_frame.png', width=width, height=height, seed=seed)
        media='first_frame.png'

    if isinstance(media, list):
        start_image = to_absolute(media.pop(0))
        if len(media) > 0:
            end_image = to_absolute(media.pop(0))
    else:
        start_image = to_absolute(media)

    ref_audio = to_absolute(audio)

    print(f"MEDIA: {start_image}")

    original_prompt = prompt

    width = int(width)
    height = int(height)
    seed = int(seed)
    
    # Initial duration estimate
    base_duration = int(estimate_duration(text)) + 1
    current_duration = base_duration
    
    if max_duration != -1:
        current_duration = min(current_duration, max_duration)
    current_duration = max(current_duration, 5)
    
    fps = 24

    if seed == -1:
        seed = random.randint(0, 1000000)

    print(f"\n🎬 Initial duration estimate: {current_duration}s")
    print(f"   Resolution: {width}x{height}")

    current_source = video_to_img(start_image, width, height, True, True)
    current_source.save('tmp.png')
    current_source_path = f'{os.getcwd()}/tmp.png'

    if ARC and prompt: 
        desc = Image.open(start_image).info.get('Description')
        if not desc:
            desc = add_metadata_char(start_image, '', seed)

        eprompt = f'The person can be described as {desc}. The person says "{text}." {prompt}.'
        return GenerateVideo(eprompt, media, output, current_duration, width, height, seed)

    if not prompt:
        prompt = "The characters stand and act naturally. "

    eprompt = prompt 

    # Iterative generation with Whisper validation
    attempt = 0
    description = ''
    
    while attempt < max_attempts:
        attempt += 1
        total_frames = (current_duration * fps) + 1
        
        print(f"\n{'='*60}")
        print(f"ATTEMPT {attempt}/{max_attempts}")
        print(f"Duration: {current_duration}s ({total_frames} frames)")
        print(f"{'='*60}")
        print("CURRENT PROMPT: ", eprompt)

        try:
            # Generate the video
            s2v(eprompt, current_source_path, end_image, ref_audio, text, output, 
                current_duration, width, height, seed)

            # Post-processing and validation
            if os.environ.get('BATCH', 'False') == 'False':
                tmp_img = video_to_img(to_absolute(output), width, height)
                tmp_img.save('tmp.png')
                description = AnalyzeImage('tmp.png', "Briefly describe this image, no more than 100 words")['analysis']

            
            
            # Validate with Whisper - extract audio from generated video
            if os.environ.get('WHISPER_VALIDATE','False') == 'True':
                print(f"\n🔍 Validating with Whisper...")
                validation_result = validate_speech_with_whisper(output, text)
            else:
                validation_result = {'complete':True, 'transcribed':'','completion_ratio':1.0}
            
            if validation_result['complete']:
                print(f"✅ Speech validation PASSED")
                print(f"   Transcribed: {validation_result['transcribed'][:100]}...")
                
                return {
                    "status": "success",
                    "output_path": output,
                    "frames": total_frames,
                    "description": description,
                    "prompt": eprompt,
                    "attempts": attempt,
                    "final_duration": current_duration,
                    "validation": validation_result
                }
            else:
                print(f"⚠️  Speech validation FAILED")
                print(f"   Expected: {text[:100]}...")
                print(f"   Got: {validation_result['transcribed'][:100]}...")
                print(f"   Completion: {validation_result['completion_ratio']:.1%}")
                
                if attempt >= max_attempts:
                    print(f"\n❌ Max attempts reached. Using last generation.")
                    break
                
                # Increase duration by 20-30% for next attempt
                duration_increase = max(2, int(current_duration * 0.25))
                current_duration += duration_increase
                
                if max_duration != -1 and current_duration > max_duration:
                    print(f"\n⚠️  Duration would exceed max_duration ({max_duration}s). Stopping.")
                    break
                
                print(f"\n🔄 Retrying with increased duration: {current_duration}s")
                
        except Exception as e:
            print(f"❌ Error on attempt {attempt}: {e}")
            if attempt >= max_attempts:
                raise
            # Still retry with increased duration
            duration_increase = max(2, int(current_duration * 0.25))
            current_duration += duration_increase
            print(f"🔄 Retrying with increased duration: {current_duration}s")
    
    # Final return after all attempts
    return {
        "status": "partial" if attempt > 1 else "success",
        "output_path": output,
        "frames": (current_duration * fps) + 1,
        "description": description,
        "prompt": eprompt,
        "attempts": attempt,
        "final_duration": current_duration
    }


