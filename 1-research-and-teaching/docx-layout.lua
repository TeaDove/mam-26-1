local page_break = '<w:p><w:r><w:br w:type="page"/></w:r></w:p>'
local toc = '<w:p><w:fldSimple w:instr=" TOC \\o &quot;1-2&quot; \\h "/></w:p>'

function RawBlock(block)
  if FORMAT ~= "docx" or block.format ~= "latex" then
    return nil
  end
  if block.text == "\\clearpage" or block.text == "\\newpage" then
    return pandoc.RawBlock("openxml", page_break)
  end
  if block.text == "\\tableofcontents" then
    return {pandoc.Para({pandoc.Strong("Содержание")}), pandoc.RawBlock("openxml", toc)}
  end
  return {}
end
