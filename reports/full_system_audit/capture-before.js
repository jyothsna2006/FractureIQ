async page => {
    await page.getByRole('button', {name:/Case workbench/}).click();
    await page.getByLabel('Primary radiograph').setInputFiles('synthetic-primary.png');
    await page.getByLabel('Second view (optional)').setInputFiles('synthetic-secondary.png');
    await page.getByLabel('Confirm pediatric research case').check();
    await page.getByRole('button',{name:'Run inference'}).click();
    await page.waitForFunction(() => !document.querySelector('#exportJson').disabled);
    for (const [name,width,height] of [['desktop',1440,1000],['tablet',820,1180],['mobile',390,844]]) {
        await page.setViewportSize({width,height});
        await page.evaluate(() => window.scrollTo(0,0));
        await page.screenshot({path:'full-audit/screenshots/before-'+name+'.png',fullPage:true});
        const baseline = await page.evaluate(() => ({
            width:innerWidth,scrollWidth:document.documentElement.scrollWidth,
            documentHeight:document.documentElement.scrollHeight,
            controls:[...document.querySelectorAll('#page-case button')].filter(e=>e.getClientRects().length).map(e=>e.textContent.trim())
        }));
        console.log(JSON.stringify({name,...baseline}));
    }
}
