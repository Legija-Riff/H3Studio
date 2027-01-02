use anyhow::{anyhow,Context,Result};
use std::{
    ffi::OsString,
    fs::{self,OpenOptions},
    io::Write,
    path::{Path,PathBuf},
    process::{Command,Stdio},
};

use crate::h3_inference::H3TextToMediaResult;

fn resolve_ffmpeg()->Result<OsString>{
    if let Some(path)=std::env::var_os("H3STUDIO_FFMPEG"){
        let candidate=PathBuf::from(&path);
        if candidate.is_file(){return Ok(path);}
        return Err(anyhow!("H3STUDIO_FFMPEG points to a missing file: {}",candidate.display()));
    }
    if let Ok(executable)=std::env::current_exe(){
        if let Some(directory)=executable.parent(){
            for candidate in [directory.join("ffmpeg.exe"),directory.join("tools").join("ffmpeg.exe"),directory.join("bin").join("ffmpeg.exe")]{
                if candidate.is_file(){return Ok(candidate.into_os_string());}
            }
        }
    }
    let command=OsString::from("ffmpeg");
    if Command::new(&command).arg("-version").stdout(Stdio::null()).stderr(Stdio::null()).status().is_ok(){
        return Ok(command);
    }
    Err(anyhow!("FFmpeg was not found. Place ffmpeg.exe beside H3Studio or set H3STUDIO_FFMPEG to its full path."))
}

fn write_stereo_pcm16_wav(path:&Path,planar:&[f32],samples_per_channel:usize,sample_rate:usize)->Result<()>{
    let expected=samples_per_channel.checked_mul(2).ok_or_else(||anyhow!("audio sample count overflow"))?;
    if samples_per_channel==0||planar.len()!=expected||sample_rate==0{return Err(anyhow!("invalid stereo audio buffer geometry"));}
    let data_bytes=expected.checked_mul(2).ok_or_else(||anyhow!("WAV data size overflow"))?;
    let data_u32=u32::try_from(data_bytes).map_err(|_|anyhow!("WAV audio exceeds the 4 GiB RIFF limit"))?;
    let rate=u32::try_from(sample_rate).map_err(|_|anyhow!("audio sample rate exceeds WAV limits"))?;
    let byte_rate=rate.checked_mul(4).ok_or_else(||anyhow!("WAV byte rate overflow"))?;
    let mut file=OpenOptions::new().write(true).create_new(true).open(path)
        .with_context(||format!("creating temporary WAV {}",path.display()))?;
    file.write_all(b"RIFF")?;
    let riff_size=36u32.checked_add(data_u32).ok_or_else(||anyhow!("WAV RIFF size exceeds 4 GiB"))?;
    file.write_all(&riff_size.to_le_bytes())?;
    file.write_all(b"WAVEfmt ")?;
    file.write_all(&16u32.to_le_bytes())?;
    file.write_all(&1u16.to_le_bytes())?;
    file.write_all(&2u16.to_le_bytes())?;
    file.write_all(&rate.to_le_bytes())?;
    file.write_all(&byte_rate.to_le_bytes())?;
    file.write_all(&4u16.to_le_bytes())?;
    file.write_all(&16u16.to_le_bytes())?;
    file.write_all(b"data")?;
    file.write_all(&data_u32.to_le_bytes())?;
    for sample in 0..samples_per_channel{
        for channel in 0..2{
            let value=planar[channel*samples_per_channel+sample].clamp(-1.0,1.0);
            let pcm=(value*32767.0).round() as i16;
            file.write_all(&pcm.to_le_bytes())?;
        }
    }
    file.flush()?;
    Ok(())
}

/// Check FFmpeg availability before starting expensive GPU inference.
pub fn ensure_ffmpeg_available()->Result<()> { resolve_ffmpeg().map(|_|()) }

/// Encode decoded H3 planar RGB frames and stereo audio to MP4 using FFmpeg.
/// FFmpeg may be bundled beside the executable, placed in tools/bin, or
/// selected with H3STUDIO_FFMPEG. No shell is used; arguments are passed
/// directly to the executable.
pub fn export_h3_mp4(path:&Path,media:&H3TextToMediaResult,width:usize,height:usize,frame_rate:usize)->Result<PathBuf>{
    if width==0||height==0||frame_rate==0{return Err(anyhow!("MP4 export dimensions and frame rate must be nonzero"));}
    let frames=media.geometry.pixel_frames;
    let pixels=width.checked_mul(height).and_then(|v|v.checked_mul(frames)).and_then(|v|v.checked_mul(3)).ok_or_else(||anyhow!("video export buffer size overflow"))?;
    if frames==0||media.video_pixels.len()!=pixels{return Err(anyhow!("decoded video buffer does not match requested MP4 dimensions"));}
    if media.audio_samples_per_channel==0||media.audio_planar.len()!=media.audio_samples_per_channel*2{return Err(anyhow!("decoded stereo audio buffer has invalid dimensions"));}
    let ffmpeg=resolve_ffmpeg()?;
    let output=path.with_extension("mp4");
    if let Some(parent)=output.parent(){fs::create_dir_all(parent).with_context(||format!("creating output directory {}",parent.display()))?;}
    let stem=output.file_stem().and_then(|v|v.to_str()).unwrap_or("h3studio-output");
    let wav=output.with_file_name(format!("{stem}.h3studio-{}.tmp.wav",std::process::id()));
    write_stereo_pcm16_wav(&wav,&media.audio_planar,media.audio_samples_per_channel,media.audio_sample_rate)?;
    let mut child=match Command::new(&ffmpeg)
        .arg("-hide_banner").arg("-loglevel").arg("error").arg("-y")
        .arg("-f").arg("rawvideo").arg("-pixel_format").arg("rgb24")
        .arg("-video_size").arg(format!("{width}x{height}"))
        .arg("-framerate").arg(frame_rate.to_string()).arg("-i").arg("pipe:0")
        .arg("-i").arg(&wav)
        .arg("-map").arg("0:v:0").arg("-map").arg("1:a:0")
        .arg("-c:v").arg("libx264").arg("-preset").arg("medium").arg("-crf").arg("18")
        .arg("-pix_fmt").arg("yuv420p").arg("-c:a").arg("aac").arg("-b:a").arg("192k")
        .arg("-movflags").arg("+faststart").arg("-shortest").arg(&output)
        .stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::piped()).spawn(){
            Ok(process)=>process,
            Err(error)=>{let _=fs::remove_file(&wav);return Err(anyhow!("starting FFmpeg failed: {error}"));}
        };
    let write_result=(||->Result<()>{
        let mut stdin=child.stdin.take().ok_or_else(||anyhow!("FFmpeg stdin was not created"))?;
        let frame_values=width*height;
        let mut rgb=vec![0u8;frame_values*3];
        for frame in 0..frames{
            for y in 0..height{for x in 0..width{let pixel=y*width+x;for channel in 0..3{
                let source=(channel*frames+frame)*frame_values+pixel;
                rgb[pixel*3+channel]=((media.video_pixels[source].clamp(-1.0,1.0)+1.0)*127.5).round() as u8;
            }}}
            stdin.write_all(&rgb).context("streaming decoded RGB frame to FFmpeg")?;
        }
        drop(stdin);
        Ok(())
    })();
    if let Err(error)=write_result{let _=child.kill();let _=child.wait();let _=fs::remove_file(&wav);return Err(error);}
    let result=child.wait_with_output().context("waiting for FFmpeg MP4 encoding")?;
    let _=fs::remove_file(&wav);
    if !result.status.success(){
        let stderr=String::from_utf8_lossy(&result.stderr);
        return Err(anyhow!("FFmpeg MP4 encoding failed with {}: {}",result.status,stderr.trim()));
    }
    Ok(output)
}

#[cfg(test)]
mod tests{
    use super::*;

    #[test]
    fn writes_stereo_pcm16_wav_header_and_interleaved_samples(){
        let path=std::env::temp_dir().join(format!("h3studio-audio-{}.wav",std::process::id()));
        let _=fs::remove_file(&path);
        write_stereo_pcm16_wav(&path,&[1.0,0.0,-1.0,0.5],2,32000).unwrap();
        let bytes=fs::read(&path).unwrap();
        let _=fs::remove_file(&path);
        assert_eq!(&bytes[..4],b"RIFF");
        assert_eq!(&bytes[8..12],b"WAVE");
        assert_eq!(u32::from_le_bytes(bytes[24..28].try_into().unwrap()),32000);
        assert_eq!(u16::from_le_bytes(bytes[22..24].try_into().unwrap()),2);
        assert_eq!(u32::from_le_bytes(bytes[40..44].try_into().unwrap()),8);
        assert_eq!(i16::from_le_bytes(bytes[44..46].try_into().unwrap()),32767);
        assert_eq!(i16::from_le_bytes(bytes[46..48].try_into().unwrap()),-32767);
    }
}
