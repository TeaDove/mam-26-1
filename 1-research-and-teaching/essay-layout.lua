local chapter = 0
local subsection = 0

function Div(block)
  if block.classes:includes("center") then
    block.attributes["custom-style"] = "Essay Cover"
    return block
  end
end

function Para(block)
  if pandoc.utils.stringify(block) == "Содержание" then
    return pandoc.Div({block}, {["custom-style"] = "Essay Contents"})
  end
end

function Header(block)
  if block.classes:includes("unnumbered") then
    return block
  end
  local number
  if block.level == 1 then
    chapter = chapter + 1
    subsection = 0
    number = tostring(chapter) .. "."
  elseif block.level == 2 then
    subsection = subsection + 1
    number = chapter .. "." .. subsection .. "."
  end
  if number then
    block.content:insert(1, pandoc.Space())
    block.content:insert(1, pandoc.Str(number))
  end
  return block
end

function Pandoc(document)
  local blocks = pandoc.List()
  for index, block in ipairs(document.blocks) do
    local next_block = document.blocks[index + 1]
    local section_break = block.t == "RawBlock"
      and block.format == "openxml"
      and block.text:find('w:type="page"', 1, true)
      and next_block
      and next_block.t == "Header"
    if not section_break then
      blocks:insert(block)
    end
  end
  document.blocks = blocks
  return document
end
