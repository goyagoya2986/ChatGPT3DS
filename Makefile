ifeq ($(strip $(DEVKITARM)),)
$(error "Please set DEVKITARM in your environment. export DEVKITARM=<path to>devkitARM")
endif

include $(DEVKITARM)/3ds_rules

TARGET   := Gemini3DS
SOURCES  := source
BUILD    := build

APP_TITLE       := Gemini3DS
APP_DESCRIPTION := Gemini API client for Nintendo 3DS
APP_AUTHOR      := Custom Build

SRC      := $(wildcard $(SOURCES)/*.cpp)
OBJ      := $(patsubst $(SOURCES)/%.cpp,$(BUILD)/%.o,$(SRC))

PORTLIBS_3DS := $(DEVKITPRO)/portlibs/3ds
CTRULIB      := $(DEVKITPRO)/libctru

ARCH     := -march=armv6k -mtune=mpcore -mfloat-abi=hard -mtp=soft
CFLAGS   := -g -Wall -O2 -mword-relocations -ffunction-sections $(ARCH) \
            -D__3DS__ -I$(PORTLIBS_3DS)/include -I$(CTRULIB)/include
CXXFLAGS := $(CFLAGS) -std=gnu++17 -fno-exceptions -fno-rtti
LDFLAGS  := -specs=3dsx.specs -g $(ARCH) \
            -L$(PORTLIBS_3DS)/lib -L$(CTRULIB)/lib
LIBS     := -lcitro2d -lcitro3d -lcurl -lmbedtls -lmbedx509 -lmbedcrypto -lz -lctru -lm

.PHONY: all clean cia

all: $(TARGET).3dsx

$(TARGET).elf: $(OBJ)
	$(CXX) $(LDFLAGS) $(OBJ) $(LIBS) -o $@

$(BUILD)/%.o: $(SOURCES)/%.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# .cia を作る場合（icon.png / banner.bnr / app.rsf をルートに配置）
cia: $(TARGET).elf
	python3 -c 'from PIL import Image; icon = Image.open("icon.png").convert("RGBA"); icon.resize((48, 48), Image.Resampling.LANCZOS).save("icon_48.png")'
	bannertool makesmdh -s "$(APP_TITLE)" -l "$(APP_TITLE)" -p "$(APP_AUTHOR)" -i icon_48.png -o icon.icn
	makerom -f cia -o $(TARGET).cia -elf $(TARGET).elf -rsf app.rsf -banner banner.bnr -icon icon.icn
	rm -f icon_48.png icon.icn

clean:
	rm -rf $(BUILD) $(TARGET).elf $(TARGET).3dsx $(TARGET).cia
