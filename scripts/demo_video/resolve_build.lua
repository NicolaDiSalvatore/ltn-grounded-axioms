-- Body of the Resolve script; make_resolve_script.py prepends SPEC, RENDERS and LOG.
local logf = assert(io.open(LOG, "w"))
local function log(...)
  local t = {}
  for i = 1, select("#", ...) do t[i] = tostring((select(i, ...))) end
  local line = table.concat(t, " ")
  print(line); logf:write(line, "\n"); logf:flush()
end
local function must(v, what)
  if not v then error("failed: " .. what, 0) end
  return v
end

local function main()
  local app = resolve or Resolve()
  log(app:GetProductName(), app:GetVersionString())
  local pm = app:GetProjectManager()
  -- always a new project, so existing ones are never touched
  local pname = "LTN demo " .. os.date("%Y-%m-%d %H%M%S")
  local project = must(pm:CreateProject(pname), "create project (save the open one first)")
  log("project", pname)
  project:SetSetting("timelineFrameRate", tostring(SPEC[1].fps))
  local pool = project:GetMediaPool()

  local cache = {}
  local function media(path)
    if not cache[path] then
      local items = pool:ImportMedia({ path })
      cache[path] = must(items and items[1], "import " .. path)
    end
    return cache[path]
  end
  local function place(clip, track, at, n)
    local r = pool:AppendToTimeline({ { mediaPoolItem = clip, startFrame = 0, endFrame = n,  -- endFrame is exclusive
     
      trackIndex = track, recordFrame = at, mediaType = 1 } })
    local item = must(r and r[1], "append to timeline")
    if item:GetDuration() ~= n or item:GetStart() ~= at then log("  MISMATCH") end
    log("  V" .. track, "at", item:GetStart(), "wanted", at, "frames", item:GetDuration(), "wanted", n)
  end

  for _, t in ipairs(SPEC) do
    log("timeline", t.name)
    local tl = must(pool:CreateEmptyTimeline(t.name), "create timeline")
    must(project:SetCurrentTimeline(tl), "select timeline")
    tl:SetSetting("useCustomSettings", "1")
    tl:SetSetting("timelineResolutionWidth", tostring(t.w))
    tl:SetSetting("timelineResolutionHeight", tostring(t.h))
    if tl:GetTrackCount("video") < 2 then must(tl:AddTrack("video"), "add caption track") end
    tl:SetTrackName("video", 1, "Demo")
    tl:SetTrackName("video", 2, "Captions")
    local at = tl:GetStartFrame()
    for _, s in ipairs(t.scenes) do
      place(media(s.path), 1, at, s.frames)
      for _, c in ipairs(s.captions) do place(media(c.path), 2, at + c.at, c.frames) end
      at = at + s.frames
    end
  end
  pm:SaveProject()

  app:OpenPage("deliver")
  local codec
  for label, id in pairs(project:GetRenderCodecs("mp4") or {}) do
    log("codec", label, id)
    if id == "H264" or (not codec and tostring(id):find("H264")) then codec = id end
  end
  must(codec, "find an H.264 encoder")
  local jobs = {}
  for i = 1, project:GetTimelineCount() do
    local tl = project:GetTimelineByIndex(i)
    for _, t in ipairs(SPEC) do
      if tl:GetName() == t.name then
        project:SetCurrentTimeline(tl)
        must(project:SetCurrentRenderFormatAndCodec("mp4", codec), "set codec")
        -- one key at a time, so the log names any setting this Resolve rejects
        local function set(key, value, required)
          local done = project:SetRenderSettings({ [key] = value })
          if not done then log("  rejected", key, value) end
          if required then must(done, "render setting " .. key) end
          return done
        end
        if not set("TargetDir", (RENDERS:gsub("/", "\\"))) then set("TargetDir", RENDERS, true) end
        set("CustomName", t.name, true)
        set("SelectAllFrames", true)
        set("ExportVideo", true)
        set("ExportAudio", false)
        set("FormatWidth", t.w)
        set("FormatHeight", t.h)
        set("VideoQuality", t.kbps)
        jobs[#jobs + 1] = must(project:AddRenderJob(), "add render job")
      end
    end
  end
  must(project:StartRendering(jobs), "start rendering")
  while project:IsRenderingInProgress() do bmd.wait(1) end
  for _, j in ipairs(jobs) do
    local s = project:GetRenderJobStatus(j)
    log("job", s.JobStatus, s.CompletionPercentage, s.Error or "")
  end
  pm:SaveProject()
  log("DONE")
end

local ok, err = pcall(main)
if not ok then log("ERROR", err) end
logf:close()
